"""Exercise the production recovery using three exact archived failures and real pinned inference."""

import argparse
import asyncio
from base64 import b64decode
import hashlib
import json
import os
from pathlib import Path
import re

import httpx
from werewolf_agent.sla_language import (
    LanguageFrontend, TEXT_WIDTH, _action_key, _digest, _json, _recovery_options,
    _validate_recovered_speech, parse_chat_payload, single_candidate_validator,
)

BASE = Path('/u/home/z/zzl/werewolf-sla-r11/production-target-outputfix-24h/trained-outputfix-v6')
RAW = BASE / 'continuations/2774013/diagnostics/d5f7677844e754740bca5c6dd10a3ddb43a1316174254cce85a2356f208eb583'
PACKETS = (
    ('35e9c2b06f6544458dd1e4edea8acede', '94802d43796c1f9e1d9de55333d490eef9c096255384c9b8a6d4590425f4348d'),
    ('8af93db80dbb4597be21c9eb0328fe5c', 'c8eee42a2a6b2cd77f1a999b47d5fe82882d2131c8f5b1d27e5413f03e0007b4'),
    ('4b33be48cd89467fb475be7f55d5bf89', '7ef2b8908793ecc6cc7c10fc5245d7ac8d71f9c5af1f17bf630f2ce508dac50e'),
)
SUFFIX = ('Propose a strategically different option from every earlier candidate. '
          'Vary the stance, intent or target, not only wording.')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packets():
    rows = []
    for i, (name, expected) in enumerate(PACKETS):
        raw = (RAW / (name + '.json')).read_bytes()
        meta = json.loads(raw)
        request = b64decode(meta['request_body_b64'], validate=True)
        response = b64decode(meta['response_body_b64'], validate=True)
        if (digest(raw) != expected or digest(request) != meta['request_body_sha256']
                or digest(response) != meta['response_body_sha256'] or meta['kind'] != 'speech'
                or meta['phase'] != 'discussion' or meta['attempt'] != i or meta['inference_seed'] != 1472309860
                or meta['source_rules'] is not False or meta['http_status'] != 200
                or meta['finish_reason'] != 'stop' or meta['validator_reason'] != 'repeated_action'):
            raise ValueError('Original private failure capture changed')
        rows.append((meta, json.loads(request), response))
    return rows


async def run(config):
    old = packets()
    meta, first, _ = old[0]
    data = json.loads(first['messages'][-1]['content'])
    candidates = data['earlier_candidates']
    prior = {_action_key(c) for c in candidates}
    obs = meta['validation_context']
    owner = (meta['owner']['game_id'], meta['owner']['seat'])
    validate = single_candidate_validator(obs, False, prior)
    for _, _, response in old:
        try:
            parse_chat_payload(json.loads(response), validate)
        except ValueError as exc:
            if str(exc) != 'Repeated candidate action':
                raise
        else:
            raise ValueError('Archived failure no longer fails the original strict validator')
    raw_body = {k: v for k, v in first.items() if k != 'seed'}
    seed = 71623
    scopes = [[mode, meta['style'], False, seed, meta['inference_seed'], TEXT_WIDTH, owner]
              for mode in ('teacher', 'policy')]
    matched = [scope for scope in scopes if all(int(_digest([seed, scope, raw_body, i])[:8], 16) == body['seed']
                                                for i, (_, body, _) in enumerate(old))]
    if len(matched) != 1 or len(prior) != 2 or len(candidates) != 2:
        raise ValueError('Previous request seeds cannot join to one original scope')
    scope = matched[0]
    endpoint = os.environ['SLA_CHAT_ENDPOINT']
    frontend = LanguageFrontend(endpoint, config['model'], config['embedding_model'], None,
        embedding_endpoint=os.environ['SLA_EMBED_ENDPOINT'], seed=seed, timeout=180,
        model_revision=config['model_revision'], embedding_revision=config['embedding_revision'],
        chat_options=config.get('chat_options'))
    await frontend.aclose()
    replayed, corrected = [], []
    async with httpx.AsyncClient(timeout=180, trust_env=False) as live:
        async def route(request):
            body = json.loads(request.content)
            if len(replayed) < len(old):
                original_meta, expected, archived_reply = old[len(replayed)]
                if body != expected or digest(request.content) != original_meta['request_body_sha256']:
                    raise ValueError('The production path changed a legacy attempt before recovery')
                replayed.append(expected['seed'])
                return httpx.Response(200, content=archived_reply, headers={'content-type': 'application/json'})
            if request.url.path.endswith('/chat/completions'):
                owned = json.loads(body['messages'][-1]['content'])
                if 'earlier_candidates' in owned or owned != {k: v for k, v in data.items() if k != 'earlier_candidates'}:
                    raise ValueError('Recovery copied the previous alternatives or changed owned evidence')
                corrected.append(body)
            reply = await live.post(request.url, content=request.content, headers={'content-type': 'application/json'})
            return httpx.Response(reply.status_code, content=reply.content, headers={'content-type': 'application/json'})

        frontend.client = httpx.AsyncClient(transport=httpx.MockTransport(route))
        async with frontend:
            receipts = []
            fresh = await frontend._single('speech', data, scope, obs, False, receipts, SUFFIX)
            slate = [*candidates, fresh]
            if len({_action_key(c) for c in slate}) != len(slate) or len(slate) != 3 or not corrected:
                raise ValueError('Production recovery failed to yield an entirely new three-option slate')
            vectors = await frontend._embeddings(
                [_json({k: v for k, v in data.items() if k != 'earlier_candidates'}), *map(_json, slate)],
                scope, receipts, phase='discussion')

        # Check all three original seeds on the successful recovery schema as a separate sensitivity check.
        paired = []
        options, prior_words = _recovery_options(prior, scope[4])
        for previous in replayed:
            body = {**corrected[-1], 'seed': previous}
            reply = await live.post(endpoint + '/chat/completions', json=body)
            reply.raise_for_status()
            response = reply.json()
            if response['choices'][0]['finish_reason'] != 'stop':
                raise ValueError('An actual same-seed GPU repair did not complete')
            properties = body['response_format']['json_schema']['schema']['properties']['action']
            pattern = properties['anyOf'][0]['pattern'] if 'anyOf' in properties else properties['pattern']
            opening = next(name for name, _, _ in options if pattern.startswith('^' + name + ' '))
            candidate = parse_chat_payload(response, lambda obj: _validate_recovered_speech(
                obj, validate, opening, prior_words))
            action = candidate['action']
            text = action if isinstance(action, str) else action['text']
            if not re.fullmatch(pattern, json.dumps(text, ensure_ascii=False)[1:-1]):
                raise ValueError('Actual recovery did not satisfy its pinned tactical-opening grammar')
            paired.append({'seed': previous, 'accepted': True, 'new_key_sha256': _digest(_action_key(candidate)),
                           'completion_tokens': response.get('usage', {}).get('completion_tokens')})
    if len(vectors) != 4 or any(len(vector) != TEXT_WIDTH for vector in vectors):
        raise ValueError('Actual replay missing complete pinned embeddings')
    return {'old_packets_sha256': [digest for _, digest in PACKETS], 'legacy_captured_seeds_verified': replayed,
            'actual_production_recovery_requests': len(corrected), 'actual_same_seed_repairs': paired,
            'unique_slate_keys': 3, 'real_embedding_rows': 4, 'embedding_width': TEXT_WIDTH,
            'recovery_path_receipts': receipts, 'production_training_games': 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--driver', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('Use the assigned Slurm GPU verification allocation')
    report = asyncio.run(run(json.loads(a.driver.read_bytes())))
    with a.out.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'recovery_path_receipts'}), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main()
