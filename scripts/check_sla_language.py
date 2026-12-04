"""Verify the SLA frontend with deterministic HTTP fixtures, without a live LLM."""

from base64 import b64decode
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def setUpModule():
    if not os.environ.get("SLURM_JOB_ID"):
        raise unittest.SkipTest("Run language frontend checks on UCLA Slurm")


def fixture_observation(status="voting", rules="altruagent"):
    return {
        "id": 0, "role": "Seer", "teammate": None, "n_round": 2, "status": status,
        "phase": "discussion" if status == "discussion" else "day_vote",
        "rules": rules, "alive": [True, True, True, True, True, True, False],
        "inference_seed": 744, "legal_actions": [1, 2, 3, 4, 7],
        "history": [
            {"round": 1, "night": "you saw player_4 is a Werewolf.",
             "secret_target": 4, "night_death": 6, "votes": {0: 3, 1: 7, 2: 3},
             "announcement": "player_6 was killed last night.",
             "discussion": ["player_1 said: Cited public fact claim.",
                            "player_2 said: Uncited noisy distraction.",
                            "player_3 privately said: I am sending a private clue."]},
            {"round": 2},
        ],
        "private_messages": [
            {"sender": 3, "text": "I am sending a private clue.", "recipients": [0], "day": 1},
            {"sender": 1, "text": "UNAUTHORIZED_OTHER_SEAT_SECRET", "recipients": [2], "day": 1},
        ],
        "investigations": {4: "wolf"},
        "roles": ["UNAUTHORIZED_SIMULATOR_ROLES"] * 7,
        "winner": "UNAUTHORIZED_TERMINAL_RESULT",
    }


class LanguageFixture:
    chat_count = 0

    def __init__(self, *, bad_deduction=0, duplicate_speech=False, bad_single=0):
        self.bad_deduction = bad_deduction
        self.duplicate_speech = duplicate_speech
        self.bad_single = bad_single
        self.requests = []
        self.wire_requests = []
        self.embedding_inputs = []

    def __call__(self, request):
        import httpx

        body = json.loads(request.content)
        path = request.url.path
        self.requests.append((str(request.url), body))
        self.wire_requests.append(request.content)
        if path.endswith("/embeddings"):
            texts = body["input"]
            self.embedding_inputs.append(texts)
            data = []
            for index in range(len(texts)):
                embedding = [0.0] * 1538
                embedding[2 * index:2 * index + 2] = [3., 4.]
                embedding[-1] = 100.
                data.append({"index": index, "embedding": embedding})
            return httpx.Response(200, json={"data": list(reversed(data)), "usage": {"total_tokens": 31}})
        if not path.endswith("/chat/completions"):
            raise AssertionError(f"Unexpected request route {path}")
        self.chat_count += 1
        data = json.loads(body["messages"][-1]["content"])
        instruction = body["messages"][0]["content"]
        if "Infer roles independently" in instruction:
            cited = [row["id"] for row in data["record"]
                     if row["kind"] != "fact" and "Cited public" in row["value"]["text"]]
            decisive = [row["id"] for row in data["record"]
                        if row["kind"] != "fact" and "New decisive evidence" in row["value"]["text"]]
            if self.bad_deduction:
                self.bad_deduction -= 1
                cited = [999]
            players = [{"seat": seat, "role": "Uncertain", "confidence": 7,
                        "reasoning": "The evidence is incomplete.", "evidence": []} for seat in range(7)]
            if decisive:
                players[1].update(role="Werewolf", confidence=9, evidence=cited + decisive)
            else:
                players[1].update(role="Villager", confidence=8, evidence=cited)
            players[4].update(role="Werewolf", confidence=9)
            result = {"players": players}
        elif "earlier_candidates" in data:
            prior = data["earlier_candidates"]
            options = [
                "My investigation points to Player4. Let's focus our vote there.",
                "Player3, what did you observe about Player4 before night ended?",
                {"text": "Can we agree on a reliable joint vote?", "recipients": [1]},
            ]
            if len(prior) == 1 and self.duplicate_speech:
                self.duplicate_speech = False
                result = prior[0]
            else:
                result = {"action": options[len(prior)], "reasoning": f"Strategy {len(prior)}."}
        elif '"candidates":' in instruction:
            choices = data["legal_actions"][:3]
            result = {"candidates": [{"action": choice, "reasoning": f"Compare Player{choice}."}
                                     for choice in choices]}
        else:
            result = {"action": data["legal_actions"][-1], "reasoning": "Wait for further evidence."}
            if self.bad_single:
                self.bad_single -= 1
                result["action"] = str(result["action"])
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
            "message": {"content": json.dumps(result)}}], "usage": {"prompt_tokens": 85, "completion_tokens": 30}})


class FrontendChecks(unittest.IsolatedAsyncioTestCase):
    async def frontend(self, fixture, cache=None, revision="fixed-chat-A", embedding_revision="fixed-embed-A",
                       loopback=False):
        import httpx
        from werewolf_agent.sla_language import LanguageFrontend

        endpoint = "http://127.0.0.1:9876/v1" if loopback else "http://fixture-chat/v1"
        frontend = LanguageFrontend(endpoint, "named-chat", "named-embed", cache,
                                     embedding_endpoint="http://fixture-embed", model_revision=revision,
                                     embedding_revision=embedding_revision, seed=99)
        await frontend.aclose()
        frontend.client = httpx.AsyncClient(transport=httpx.MockTransport(fixture))
        self.addAsyncCleanup(frontend.aclose)
        return frontend

    async def test_bc_teacher_alignment_shapes_and_valid_evidence(self):
        fixture = LanguageFixture(bad_deduction=1)
        frontend = await self.frontend(fixture)
        prepared = await frontend.prepare(fixture_observation(), teacher=True)
        self.assertEqual(len(prepared.state.player), 246)
        self.assertEqual(len(prepared.state.observation), 1536)
        self.assertEqual([len(vector) for vector in prepared.state.candidates], [1536] * 3)
        self.assertEqual(prepared.state.observation[:2], [.6, .8])
        self.assertEqual(prepared.state.candidates[prepared.teacher_index][2 + 2 * prepared.teacher_index], .6)
        self.assertEqual(prepared.state.legal, [True, True, True])
        self.assertEqual(prepared.candidates[prepared.teacher_index]["action"], 7)
        self.assertFalse(prepared.receipt["teacher_native_match"])
        self.assertEqual(prepared.state.player[22 + 63 + 4], 1.)
        self.assertEqual(prepared.state.player[22 + 63 + 7 + 6], 1.)
        self.assertEqual(prepared.state.player[22 + 63 + 14 + 3], 1.)
        self.assertEqual(prepared.state.player[22 + 63 + 14 + 7:22 + 63 + 14 + 14], [0.] * 7)
        self.assertEqual(prepared.deduction["1"]["reliability"], 8)
        self.assertEqual(prepared.deduction["4"]["reliability"], 2)
        self.assertEqual(prepared.deduction["0"]["confidence"], 6)
        record = json.loads(prepared.observation_text)["record"]
        self.assertIn("potential truth", {row["kind"] for row in record})
        self.assertNotIn("Uncited noisy", prepared.observation_text)
        self.assertEqual(len(fixture.embedding_inputs), 1)
        texts = fixture.embedding_inputs[0]
        self.assertEqual(texts[0], prepared.observation_text)
        self.assertEqual([json.loads(text) for text in texts[1:]], prepared.candidates)
        self.assertEqual(prepared.receipt["calls"][0]["status"], "ValueError")
        self.assertEqual(prepared.receipt["calls"][1]["status"], "ok")
        self.assertEqual(prepared.receipt["calls"][1]["completion_tokens"], 30)

    async def test_iterative_distinct_speech_and_private_message_filter(self):
        fixture = LanguageFixture(duplicate_speech=True)
        frontend = await self.frontend(fixture)
        prepared = await frontend.prepare(fixture_observation("discussion"))
        self.assertEqual(prepared.teacher_index, -1)
        self.assertEqual(len({json.dumps(row["action"], sort_keys=True) for row in prepared.candidates}), 3)
        self.assertEqual(prepared.candidates[-1]["action"]["recipients"], [1])
        speech_calls = [json.loads(body["messages"][-1]["content"])
                        for _, body in fixture.requests if "messages" in body][1:]
        self.assertEqual([len(data["earlier_candidates"]) for data in speech_calls], [0, 1, 1, 2])
        self.assertEqual(speech_calls[-1]["earlier_candidates"], prepared.candidates[:2])
        for _, body in fixture.requests:
            self.assertNotIn("UNAUTHORIZED_", json.dumps(body))
        original = json.loads(fixture.requests[0][1]["messages"][-1]["content"])["record"]
        private = [row["value"] for row in original if row["value"].get("visibility") == "seat-private"]
        self.assertEqual([row["recipients"] for row in private], [[0]])
        self.assertEqual(sum("sending a private clue" in json.dumps(row) for row in original), 1)
        self.assertEqual([call["status"] for call in prepared.receipt["calls"] if call["kind"] == "speech"],
                         ["ok", "ValueError", "ok", "ok"])

    async def test_invalid_citations_fail_with_safe_receipt(self):
        from werewolf_agent.sla_language import LanguageError

        fixture = LanguageFixture(bad_deduction=3)
        frontend = await self.frontend(fixture)
        with self.assertRaises(LanguageError) as rejected:
            await frontend.prepare(fixture_observation())
        calls = rejected.exception.receipt["calls"]
        self.assertEqual([row["status"] for row in calls], ["ValueError"] * 3)
        self.assertEqual(len({row["sha256"] for row in calls}), 3)
        self.assertFalse(fixture.embedding_inputs)
        self.assertNotIn("private clue", repr(calls))

    async def test_owned_diagnostics_preserve_wire_bytes_and_rejections(self):
        from werewolf_agent.sla_language import DIAGNOSTIC_ENV, LanguageError

        obs = {**fixture_observation(), "owner": {"game_id": "opaque/fixture", "seat": 0}}
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            records = base / "diagnostics"
            plain = LanguageFixture(bad_deduction=1, bad_single=3)
            captured = LanguageFixture(bad_deduction=1, bad_single=3)
            with patch.dict(os.environ, {DIAGNOSTIC_ENV: ""}):
                uninstrumented = await self.frontend(plain, loopback=True)
            with patch.dict(os.environ, {DIAGNOSTIC_ENV: str(records)}):
                instrumented = await self.frontend(captured, loopback=True)
            with self.assertRaises(LanguageError) as first:
                await uninstrumented.choose(obs, style="proactive")
            with self.assertRaises(LanguageError) as second:
                await instrumented.choose(obs, style="proactive")
            self.assertEqual(plain.wire_requests, captured.wire_requests)
            baseline, active = first.exception.receipt["calls"], second.exception.receipt["calls"]
            self.assertEqual([(row["status"], row["sha256"]) for row in baseline],
                             [(row["status"], row["sha256"]) for row in active])
            self.assertEqual(sum("diagnostic_file" in row for row in active), 4)
            self.assertNotIn("private clue", repr(active))
            self.assertEqual(records.stat().st_mode & 0o777, 0o700)
            observed_digests = {hashlib.sha256(body).hexdigest() for body in captured.wire_requests}
            for row in active:
                if "diagnostic_file" not in row:
                    continue
                path = records / row["diagnostic_file"]
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
                raw = path.read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), row["diagnostic_sha256"])
                record = json.loads(raw)
                request = b64decode(record["request_body_b64"])
                response = b64decode(record["response_body_b64"])
                self.assertIn(hashlib.sha256(request).hexdigest(), observed_digests)
                self.assertNotIn(b"UNAUTHORIZED_", request)
                self.assertEqual(record["owner"], obs["owner"])
                self.assertEqual(record["phase"], "day_vote")
                self.assertEqual(record["finish_reason"], "stop")
                self.assertEqual(record["http_status"], 200)
                if record["kind"] == "single":
                    self.assertEqual(row["validator_reason"], "illegal_action")
                    self.assertEqual(record["validator_message"], "Candidate used an illegal action ID")
                    self.assertEqual(record["structure"]["action_type"], "str")
                    self.assertIn(b'"action":', b64decode(record["response_body_b64"]).replace(b'\\"', b'"'))
                else:
                    self.assertIn(b"private clue", request)
                self.assertEqual(hashlib.sha256(response).hexdigest(), row["response_body_sha256"])

            excluded = base / "credentialed"
            with patch.dict(os.environ, {DIAGNOSTIC_ENV: str(excluded)}):
                credentialed = await self.frontend(LanguageFixture(bad_single=3), loopback=True)
            credentialed.api_key = "fixture-only-header"
            with self.assertRaises(LanguageError) as denied:
                await credentialed.choose(obs)
            statuses = [row.get("diagnostic_status") for row in denied.exception.receipt["calls"]]
            self.assertEqual(statuses, [None] + ["local_uncredentialed_only"] * 3)
            self.assertFalse(excluded.exists())

    def test_reproduction_observation_is_narrow_and_owner_visible(self):
        from scripts.reproduce_sla_failure import owned_observation

        captured = owned_observation(fixture_observation())
        payload = json.dumps(captured)
        self.assertNotIn("UNAUTHORIZED_", payload)
        self.assertEqual(len(captured["private_messages"]), 1)
        self.assertIn("private clue", payload)
        self.assertNotIn("privately said:", payload)

    async def test_cache_is_exact_to_input_seed_revision_and_mode(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            fixture = LanguageFixture()
            first = await self.frontend(fixture, cache)
            obs = fixture_observation()
            baseline = await first.prepare(obs)
            self.assertEqual(len(fixture.requests), 3)
            cached = await first.prepare(obs)
            self.assertEqual(len(fixture.requests), 3)
            self.assertEqual([row["status"] for row in cached.receipt["calls"]], ["cached"] * 3)
            self.assertEqual(baseline.state, cached.state)
            changed = await self.frontend(fixture, cache, revision="fixed-chat-B", embedding_revision="fixed-embed-B")
            revised = await changed.prepare(obs)
            self.assertEqual(len(fixture.requests), 6)
            self.assertTrue(all(a["sha256"] != b["sha256"] for a, b in
                                zip(baseline.receipt["calls"], revised.receipt["calls"])))
            await first.prepare({**obs, "inference_seed": 745})
            self.assertEqual(len(fixture.requests), 9)
            await first.prepare(obs, teacher=True)
            self.assertEqual(len(fixture.requests), 13)
            self.assertTrue(all(path.stat().st_mode & 0o077 == 0 for path in cache.iterdir()))
            self.assertTrue(all(body["model"] == ("named-embed" if "fixture-embed" in url else "named-chat")
                                for url, body in fixture.requests))

    async def test_owned_claims_are_pruned_and_new_evidence_changes_belief(self):
        fixture = LanguageFixture()
        frontend = await self.frontend(fixture)
        observation = fixture_observation()
        observation["owner"] = {"game_id": "first-game", "seat": 0}
        first = await frontend.prepare(observation)
        self.assertEqual(first.deduction["1"]["role"], "Villager")
        observation["history"][1]["discussion"] = ["player_1 said: New decisive evidence."]
        observation["inference_seed"] = 745
        observation["no_elimination_days"] = 1
        second = await frontend.prepare(observation)
        self.assertEqual(second.deduction["1"]["role"], "Werewolf")
        self.assertEqual(second.deduction["1"]["reliability"], 2)
        observation["history"][1]["discussion"].append("player_1 said: Uncited new distraction.")
        observation["inference_seed"] = 746
        third = await frontend.prepare(observation)
        self.assertEqual(third.deduction["1"]["role"], "Werewolf")
        deduction_prompts = [json.loads(body["messages"][-1]["content"])
                             for _, body in fixture.requests
                             if "messages" in body and "Infer roles independently" in body["messages"][0]["content"]]
        self.assertEqual(len(deduction_prompts), 3)
        initial, changed, after = deduction_prompts
        self.assertNotIn("prior_deduction", initial)
        self.assertEqual(changed["prior_deduction"]["1"], {"role": "Villager", "confidence": 8, "reliability": 8})
        self.assertEqual(after["prior_deduction"]["1"], {"role": "Werewolf", "confidence": 9, "reliability": 2})
        self.assertIn("Uncited noisy", json.dumps(initial))
        self.assertNotIn("Uncited noisy", json.dumps(changed))
        self.assertNotIn("Uncited noisy", json.dumps(after))
        self.assertNotIn("I am sending a private clue", json.dumps(after))
        new_categories = {row["value"]["text"]: row["kind"] for row in after["record"] if row["kind"] != "fact"}
        self.assertEqual(new_categories["Cited public fact claim."], "potential deception")
        self.assertEqual(new_categories["New decisive evidence."], "potential deception")
        self.assertIn("Uncited new distraction.", new_categories)
        source_rows = {row["id"]: row for row in changed["record"]}
        self.assertEqual([source_rows[index]["value"]["text"] for index in second.deduction["1"]["evidence"]],
                         ["Cited public fact claim.", "New decisive evidence."])

    async def test_game_and_seat_owners_are_independent(self):
        fixture = LanguageFixture()
        frontend = await self.frontend(fixture)
        observation = fixture_observation()
        await frontend.prepare({**observation, "owner": {"game_id": "first-game", "seat": 0}})
        await frontend.prepare({**observation, "owner": {"game_id": "second-game", "seat": 0}})
        other_seat = {**observation, "id": 2, "role": "Villager", "history": [{"round": 1}, {"round": 2}],
                      "owner": {"game_id": "first-game", "seat": 2}}
        await frontend.prepare(other_seat)
        deduction_prompts = [json.loads(body["messages"][-1]["content"]) for _, body in fixture.requests
                             if "messages" in body and "Infer roles independently" in body["messages"][0]["content"]]
        self.assertEqual(len(deduction_prompts), 3)
        self.assertTrue(all("prior_deduction" not in prompt for prompt in deduction_prompts))
        self.assertIn("Uncited noisy", json.dumps(deduction_prompts[1]))
        self.assertNotIn("Cited public", json.dumps(deduction_prompts[2]))
        with self.assertRaises(ValueError):
            await frontend.prepare({**observation, "owner": {"game_id": "first-game", "seat": 2}})
        frontend.discard_game("first-game")
        frontend.discard_game("second-game")
        self.assertFalse(frontend.memories)
        self.assertFalse(frontend.owner_locks)

    async def test_real_environment_views_enter_frontend_without_privilege(self):
        from werewolf_agent.sla_environment import SLAEnvironment

        environment = SLAEnvironment(rules="altruagent")
        roles = ("Seer", "Werewolf", "Villager", "Werewolf", "Villager", "Villager", "Villager")
        environment.reset(roles=roles)
        views, _, _, hidden_info = environment.step([1, None, None, None, None, None, None])
        self.assertEqual(views[0]["investigations"], {1: "wolf"})
        self.assertIn("roles", hidden_info)
        environment.send_private(0, 1, "separate private marker")
        views, _, _, _ = environment.step(["Public message.", None, None, None, None, None, None])
        self.assertEqual([row["text"] for row in views[1]["private_messages"]], ["separate private marker"])
        self.assertFalse(views[1]["investigations"])
        views, _, _, _ = environment.step([None, "Different public message.", None, None, None, None, None])
        self.assertFalse(views[2]["private_messages"])
        fixture = LanguageFixture()
        frontend = await self.frontend(fixture)
        prepared = await frontend.prepare(views[2])
        self.assertNotIn("separate private marker", prepared.observation_text)
        self.assertNotIn("separate private marker", json.dumps(fixture.requests))
        self.assertNotIn("verified_seer_results", json.dumps(fixture.requests))


class RepairAdmissionChecks(unittest.TestCase):
    def test_only_complete_covered_owned_candidate_failures_are_admitted(self):
        import sys
        from werewolf_agent.sla_language import _json, write_diagnostic

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from run_sla_repair_services import admit_structured_repair
        finally:
            sys.path.pop(0)
        owner = {"game_id": "repair-admission-fixture", "seat": 0}

        def evidence(root, *, rationale="Valid rationale", action="1", reason="illegal_action",
                     finish="stop", discussion=False, foreign=False):
            obs = {**fixture_observation("discussion" if discussion else "voting"),
                   "owner": owner, "inference_seed": 17}
            snapshot = {"observation": obs}
            input_receipt = write_diagnostic(root / "private-repro-inputs", (owner["game_id"], 0),
                {"kind": "owned_decision_input"}, {}, _json(snapshot).encode(), b"")
            calls = [{"kind": "deduction", "status": "ok"}]
            for attempt in range(3):
                body = {"choices": [{"finish_reason": finish, "message": {
                    "content": _json({"action": action, "reasoning": rationale})}}]}
                receipt = write_diagnostic(root / "diagnostics", (owner["game_id"], int(foreign)),
                    {"kind": "single", "validator_reason": reason, "validator_stage": "response_validation",
                     "phase": obs["phase"], "inference_seed": 17, "http_status": 200,
                     "finish_reason": finish}, {}, b"{}", _json(body).encode())
                calls.append({"kind": "single", "status": "ValueError", "attempt": attempt, **receipt})
            (root / "summary.json").write_text(_json({"status": "strict_frontend_failure",
                "calls": calls, "replay_input": input_receipt}))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "accepted"
            root.mkdir(mode=0o700)
            evidence(root)
            admitted = admit_structured_repair(root)
            self.assertEqual(admitted["candidate_kind"], "single")
            self.assertEqual(admitted["reason_codes"], ["illegal_action"] * 3)
            self.assertEqual(admitted["owner"], owner)
            excluded = (
                {"rationale": " ", "action": 1, "reason": "missing_rationale"},
                {"finish": "length", "reason": "incomplete_completion"},
                {"discussion": True, "action": "__PASS__", "reason": "invalid_statement"},
                {"foreign": True},
            )
            for index, options in enumerate(excluded):
                folder = Path(temporary) / str(index)
                folder.mkdir(mode=0o700)
                evidence(folder, **options)
                with self.assertRaises(ValueError):
                    admit_structured_repair(folder)



class StructuredProtocolChecks(unittest.IsolatedAsyncioTestCase):
    frontend = FrontendChecks.frontend

    def test_wire_schema_controls_shape_and_retains_word_validator(self):
        import re
        from werewolf_agent import sla_language as v3
        vote = fixture_observation()
        schema = v3.response_schema("single", vote, False)["json_schema"]["schema"]
        self.assertEqual(schema["required"], ["action", "reasoning"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["action"], {"type": "integer", "enum": [1, 2, 3, 4, 7]})
        slate = v3.response_schema("actions", {**vote, "legal_actions": [1, 2]}, False)
        array = slate["json_schema"]["schema"]["properties"]["candidates"]
        self.assertEqual((array["minItems"], array["maxItems"]), (2, 2))
        self.assertEqual(array["items"]["properties"]["action"]["enum"], [1, 2])

        speech = {**fixture_observation("discussion"), "private_recipients": [3, 4]}
        forms = v3.candidate_schema(speech, False)["properties"]["action"]["anyOf"]
        self.assertEqual(forms[1]["required"], ["text", "recipients"])
        recipients = forms[1]["properties"]["recipients"]
        self.assertEqual((recipients["minItems"], recipients["maxItems"]), (0, 1))
        self.assertEqual(recipients["items"]["enum"], [3, 4])
        self.assertEqual(v3.candidate_schema(speech, True)["properties"]["action"], forms[0])
        pattern = re.compile(forms[0]["pattern"])
        words50 = " ".join(["yes"] * 50)
        for text in ('Say "vote"\\public next', "one", words50, "x" * 40):
            with self.subTest(text=text):
                self.assertIsNotNone(pattern.fullmatch(json.dumps(text, ensure_ascii=False)[1:-1]))
        for text in ("", " ", " hello", "hello ", "alpha  beta", "alpha\u00a0beta", "alpha\nbeta",
                     " ".join(["yes"] * 51), words50 + "\u205f" * 201, words50 + "\n" * 398, "x" * 41):
            with self.subTest(text=text):
                self.assertIsNone(pattern.fullmatch(json.dumps(text, ensure_ascii=False)[1:-1]))
        for action, rationale in (("7", "quote"), (True, "boolean"), (0, "illegal"), (1, "")):
            with self.assertRaises(ValueError):
                v3._candidate({"action": action, "reasoning": rationale}, vote, False)
        for invalid in ({"text": "Ask for evidence", "recipients": [0]},
                        {"text": "Ask for evidence", "recipients": [3, 4]},
                        {"text": " ".join(["yes"] * 51), "recipients": []}):
            with self.assertRaises(ValueError):
                v3._candidate({"action": invalid, "reasoning": "strategy"}, speech, False)
        for finish in ("length", "error"):
            with self.assertRaisesRegex(ValueError, "Incomplete completion"):
                v3.parse_chat_payload({"choices": [{"finish_reason": finish, "message": {
                    "content": '{"action":1,"reasoning":"supported"}'}}]}, lambda row: row)

    async def test_structured_candidate_requests_keep_strict_validation(self):
        from werewolf_agent import sla_language as v3
        fixture = LanguageFixture()
        frontend = await self.frontend(fixture, loopback=True)
        await frontend.prepare(fixture_observation(), teacher=True)
        await frontend.choose(fixture_observation(), style="proactive")
        await frontend.prepare(fixture_observation("discussion"))
        for _, body in fixture.requests:
            if "messages" not in body:
                continue
            fmt = body["response_format"]
            self.assertEqual(fmt["type"], "json_schema")
            self.assertTrue(fmt["json_schema"]["strict"])
            if "Infer roles independently" in body["messages"][0]["content"]:
                record = json.loads(body["messages"][-1]["content"])["record"]
                self.assertEqual(fmt, v3.deduction_schema(record, False))
        invalid = await self.frontend(LanguageFixture(bad_single=3), loopback=True)
        with self.assertRaises(v3.LanguageError):
            await invalid.choose(fixture_observation(), style="proactive")


    def test_deduction_wire_uses_only_owned_citations_and_preserves_strict_decoder(self):
        from werewolf_agent import sla_language as module
        record = [{"id": 1}, {"id": 6}, {"id": 1}]
        schema = module.deduction_schema(record, False)["json_schema"]["schema"]
        players = schema["properties"]["players"]
        self.assertEqual((players["minItems"], players["maxItems"]), (7, 7))
        for seat, entry in enumerate(players["prefixItems"]):
            fields = entry["properties"]
            self.assertEqual(fields["seat"], {"type": "integer", "const": seat})
            self.assertNotIn("Doctor", fields["role"]["enum"])
            self.assertIn("Uncertain", fields["role"]["enum"])
            self.assertEqual(fields["confidence"]["enum"], list(range(5, 11)))
            self.assertEqual(fields["evidence"], {"type": "array", "maxItems": 2,
                                                   "items": {"type": "integer", "enum": [1, 6]}})
        empty = module.deduction_schema([], True)["json_schema"]["schema"]
        fields = empty["properties"]["players"]["prefixItems"][0]["properties"]
        self.assertEqual(fields["evidence"], {"type": "array", "maxItems": 0})
        self.assertIn("Doctor", fields["role"]["enum"])
        response = {"players": [{"seat": seat, "role": "Villager", "confidence": 7,
                                 "reasoning": "A bounded fixture", "evidence": [1]} for seat in range(7)]}
        self.assertEqual(len(module._deduction(response, record, False)), 7)
        response["players"][0]["evidence"] = [0]
        with self.assertRaisesRegex(ValueError, "Invalid role, confidence, rationale or evidence"):
            module._deduction(response, record, False)


    def test_wire_rationales_are_bounded_without_changing_decoded_validation(self):
        from werewolf_agent import sla_language as module
        expected = {"type": "string", "minLength": 1, "maxLength": 240}
        vote = fixture_observation()
        speech = fixture_observation("discussion")
        for kind, obs in (("single", vote), ("teacher", vote), ("speech", speech), ("actions", vote)):
            properties = module.response_schema(kind, obs, False)["json_schema"]["schema"]["properties"]
            if kind == "actions":
                properties = properties["candidates"]["items"]["properties"]
            self.assertEqual(properties["reasoning"], expected)
        facts = [{"id": 1}, {"id": 6}]
        schema = module.deduction_schema(facts, False)["json_schema"]["schema"]
        for entry in schema["properties"]["players"]["prefixItems"]:
            self.assertEqual(entry["properties"]["reasoning"], expected)
        legacy_rationale = "x" * 241
        self.assertEqual(module._candidate({"action": 1, "reasoning": legacy_rationale}, vote, False)["reasoning"],
                         legacy_rationale)
        response = {"players": [{"seat": seat, "role": "Villager", "confidence": 7,
                                 "reasoning": legacy_rationale, "evidence": [1]} for seat in range(7)]}
        self.assertEqual(module._deduction(response, facts, False)["0"]["reasoning"], legacy_rationale)


if __name__ == "__main__":
    unittest.main()
