"""Regression fixtures for duplicate recovery and preserved incomplete cohorts."""

from base64 import b64decode
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from scripts.check_sla_driver import FixtureFrontend, fixture_driver
from scripts import check_sla_language as fixtures
from werewolf_agent import sla_language as language
from werewolf_agent.sla_driver import CollectionIncomplete


def setUpModule():
    if not os.environ.get('SLURM_JOB_ID'):
        raise unittest.SkipTest('Run with the assigned UCLA compute allocation')


def reply(action, finish='stop'):
    return httpx.Response(200, json={'choices': [{'finish_reason': finish, 'message': {
        'content': json.dumps({'action': action, 'reasoning': 'Fixture strategy.'})}}]})


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def speech(self, source, failures=3, exhaust=False, malformed=False, copied_tail=False,
                     legacy_http=False, recovery_http=False):
        requests = []
        prior = [{'action': 'Vote on this evidence.', 'reasoning': 'Earlier rationale.'}]
        obs = {**fixtures.fixture_observation('discussion'), 'private_recipients': [1, 3]}
        data = {'phase': 'discussion', 'record': [{'id': 2}], 'earlier_candidates': prior}
        scope = ['teacher', 'default', source, 99, 1472309860, 1536, None]
        frontend = language.LanguageFrontend('http://127.0.0.1:9876/v1', 'mock-chat', 'mock-embed', None, seed=99)
        await frontend.aclose()

        def transport(request):
            body = json.loads(request.content)
            requests.append(body)
            user = json.loads(body['messages'][-1]['content'])
            if 'earlier_candidates' in user:
                if len(requests) <= failures:
                    if legacy_http:
                        return httpx.Response(500)
                    if malformed and len(requests) == 1:
                        return reply(prior[0]['action'], finish='length')
                    duplicate = 'VOTE, on this evidence!' if source else {
                        'text': 'VOTE, on this evidence!', 'recipients': []}
                    return reply(duplicate)
                return reply('Compare this new witness statement.')
            schema = body['response_format']['json_schema']['schema']['properties']['action']
            pattern = schema['pattern'] if source else schema['anyOf'][0]['pattern']
            opener = next(title for title, _ in language._RECOVERY_OPENINGS if pattern.startswith('^' + title + ' '))
            if recovery_http:
                return httpx.Response(400)
            if exhaust:
                return reply({'text': opener + ' we should ask together.', 'recipients': [0]}) if not source else reply('Ignore this opening.')
            if copied_tail and len(requests) == 4:
                return reply(opener + ' Vote on this evidence.')
            return reply(opener + ' supports the public timeline here?' if source else {
                'text': opener + ' supports the public timeline here?', 'recipients': [3]})

        frontend.diagnostics = None
        frontend.client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        receipts = []
        async with frontend:
            if exhaust or malformed or legacy_http or recovery_http:
                with self.assertRaises(language.LanguageError):
                    await frontend._single('speech', data, scope, obs, source, receipts)
                self.assertEqual(len(requests), 5 if exhaust or recovery_http else 3)
            else:
                accepted = await frontend._single('speech', data, scope, obs, source, receipts)
                self.assertNotIn(language._action_key(accepted), {language._action_key(row) for row in prior})
            base = {key: value for key, value in requests[0].items() if key != 'seed'}
            for attempt, request in enumerate(requests[:min(len(requests), 3)]):
                self.assertEqual({k: v for k, v in request.items() if k != 'seed'}, base)
                self.assertEqual(request['seed'], int(language._digest([99, scope, base, attempt])[:8], 16))
            for request in requests[3:]:
                self.assertNotIn('Earlier rationale.', json.dumps(request))
                self.assertEqual(json.loads(request['messages'][-1]['content']), {
                    'phase': 'discussion', 'record': [{'id': 2}]})
        return requests, receipts

    async def test_private_and_public_duplicates_get_model_generated_recovery(self):
        for source in (False, True):
            requests, receipts = await self.speech(source)
            self.assertEqual(len(requests), 4)
            self.assertEqual(sum(bool(row.get('complete_duplicate')) for row in receipts), 3)
            self.assertEqual(receipts[-2]['status'], 'recovery_requested')

    async def test_success_without_exhaustion_keeps_original_path(self):
        requests, receipts = await self.speech(False, failures=1)
        self.assertEqual(len(requests), 2)
        self.assertFalse(any(row['status'] == 'recovery_requested' for row in receipts))

    async def test_recovery_fails_closed_after_two_illegal_replies(self):
        await self.speech(False, exhaust=True)
        await self.speech(True, exhaust=True)

    async def test_incomplete_response_does_not_trigger_duplicate_recovery(self):
        await self.speech(False, malformed=True)

    async def test_http_errors_cannot_trigger_or_satisfy_duplicate_recovery(self):
        _, original = await self.speech(False, legacy_http=True)
        self.assertEqual([row['status'] for row in original], [500] * 3)
        _, recovery = await self.speech(False, recovery_http=True)
        self.assertEqual([row['status'] for row in recovery[-4:]],
                         ['recovery_requested', 400, 'recovery_requested', 400])

    def test_distinct_legal_audiences_are_not_relabelled_as_duplicates(self):
        obs = {**fixtures.fixture_observation('discussion'), 'private_recipients': [1, 3]}
        private = {'action': {'text': 'What changed last night?', 'recipients': [1]}, 'reasoning': 'Fixture'}
        other = {**private, 'action': {**private['action'], 'recipients': [3]}}
        decoded = language.single_candidate_validator(obs, False, {language._action_key(private)})(other)
        self.assertEqual(decoded, other)

    async def test_recovery_rejects_adding_an_opener_to_verbatim_prior_text(self):
        requests, receipts = await self.speech(False, copied_tail=True)
        self.assertEqual(len(requests), 5)
        self.assertEqual([row['status'] for row in receipts[-4:]],
                         ['recovery_requested', 'ValueError', 'recovery_requested', 'ok'])

    async def test_rejected_wire_links_exact_pre_call_owner_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'diagnostics'
            obs = {**fixtures.fixture_observation(), 'owner': {'game_id': 'fixture-index', 'seat': 0}, 'inference_seed': 11}
            with patch.dict(os.environ, {language.DIAGNOSTIC_ENV: str(root)}):
                frontend = await fixtures.FrontendChecks.frontend(self, fixtures.LanguageFixture(bad_single=3),
                                                                 loopback=True)
                try:
                    with self.assertRaises(language.LanguageError):
                        await frontend.choose(obs)
                finally:
                    await frontend.aclose()
            indexes = [json.loads(path.read_bytes()) for path in (root / 'failed-attempt-index').glob('*.json')]
            self.assertEqual(len(indexes), 3)
            replay = {row['replay_input']['diagnostic_file'] for row in indexes}
            self.assertEqual(len(replay), 1)
            for row in indexes:
                evidence = root / row['evidence']['diagnostic_file']
                self.assertEqual(hashlib.sha256(evidence.read_bytes()).hexdigest(), row['evidence']['diagnostic_sha256'])
                self.assertEqual(row['identity']['owner'], obs['owner'])
                self.assertEqual(row['identity']['inference_seed'], 11)
            record = root / 'private-repro-inputs' / next(iter(replay))
            snapshot = json.loads(b64decode(json.loads(record.read_bytes())['request_body_b64']))
            self.assertEqual(snapshot['observation']['owner'], obs['owner'])
            self.assertIsNone(snapshot['memory'])
            self.assertNotIn('UNAUTHORIZED_', json.dumps(snapshot))
            self.assertFalse(frontend.diagnostic_inputs)

    async def test_fatal_wire_and_owned_input_survive_normal_diagnostic_quota(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'diagnostics'
            obs = {**fixtures.fixture_observation(), 'owner': {'game_id': 'fixture-reserve', 'seat': 0},
                   'inference_seed': 33}
            with patch.dict(os.environ, {language.DIAGNOSTIC_ENV: str(root)}), patch.object(
                    language, '_DIAGNOSTIC_MAX_FILES', 0):
                frontend = await fixtures.FrontendChecks.frontend(self, fixtures.LanguageFixture(bad_single=3),
                                                                 loopback=True)
                with self.assertRaises(language.LanguageError) as failed:
                    await frontend.choose(obs)
            self.assertEqual(failed.exception.receipt['fatal_diagnostic']['diagnostic_status'], 'captured')
            paths = list((root / 'failed-attempt-index').glob('*.json'))
            self.assertEqual(len(paths), 1)
            row = json.loads(paths[0].read_bytes())
            self.assertEqual(row['identity']['inference_seed'], 33)
            witness = json.loads((root / row['evidence']['diagnostic_file']).read_bytes())
            self.assertTrue(witness['fatal_reserve'])
            self.assertEqual(witness['attempt'], 2)


class CohortTests(unittest.TestCase):
    def test_failed_game_preserved_healthy_sibling_cached_without_returning_partial_cohort(self):
        with tempfile.TemporaryDirectory() as temporary:
            audit = Path(temporary)
            driver = fixture_driver(audit, 'altruagent')
            seed = 71623
            broken = driver._game('bc-train', seed, 0, ()).game_id

            class Frontend(FixtureFrontend):
                async def choose(self, view, style):
                    self.check(view)
                    return await super().choose(view, style)

                async def prepare(self, view, teacher=False):
                    self.check(view)
                    return await super().prepare(view, teacher)

                @staticmethod
                def check(view):
                    if view['owner']['game_id'] == broken:
                        raise language.LanguageError('fixture owner exhaustion', [])

            driver._frontend = lambda _: Frontend()
            with self.assertRaises(CollectionIncomplete):
                driver.demonstrations('train', 2, seed)
            terminal = [json.loads(line) for line in (audit / 'games.jsonl').read_text().splitlines()]
            self.assertEqual(len(terminal), 1)
            self.assertNotEqual(terminal[0]['game_id'], broken)
            self.assertEqual(len(list((audit / 'demonstrations').glob('*.pt'))), 1)
            failures = [json.loads(line) for line in (audit / 'failures.jsonl').read_text().splitlines()]
            self.assertTrue(failures)
            self.assertTrue(all(row['game_id'] == broken and row['tick'] == 0 for row in failures))
            driver._frontend = lambda _: FixtureFrontend()
            self.assertEqual(len({row.game_id for row in driver.demonstrations('train', 2, seed)}), 2)
            self.assertEqual(driver.demonstration_metrics['reused_teacher_games'], 1)


if __name__ == '__main__':
    unittest.main()
