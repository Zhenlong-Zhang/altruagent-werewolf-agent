"""Seat-scoped AltruAgent observations for the SLA language frontend."""

from types import SimpleNamespace

from .beliefs import seat_from_name
from .strategy_state import compile_observation, envelope


ROLES = {"wolf": "Werewolf", "seer": "Seer", "villager": "Villager"}
STATUS = {"night_wolf": "night", "night_seer": "night", "day_vote": "voting"}


def visible_messages(actor, ledger, values, day, window_days=None):
    """Merge owned envelopes and accept a later correction to an inferred day."""
    window_days = window_days or {}
    received = {}
    for value in values:
        row = envelope(value, actor)
        sequence = row["seq"]
        if row["move_index"] is not None and (type(row["move_index"]) is not int or row["move_index"] < 0):
            raise ValueError("Invalid SDK transcript move index")
        previous = received.get(sequence, ledger.get(sequence))
        declared = row["day"] is not None
        if declared and (type(row["day"]) is not int or not 1 <= row["day"] <= day):
            raise ValueError("SDK message round is out of range")
        if previous:
            if (any(row[key] != previous[key] for key in ("sender", "recipients", "content", "type"))
                    or (row["move_index"] is not None and previous["move_index"] is not None
                        and row["move_index"] != previous["move_index"])):
                raise ValueError("The same SDK sequence changed its content or audience")
            if declared and previous.get("day_declared") and row["day"] != previous["day"]:
                raise ValueError("The same SDK sequence changed its declared round")
            if declared and not previous.get("day_declared"):
                received[sequence] = {**previous, "day": row["day"], "day_declared": True}
            elif not previous.get("day_declared") and row["move_index"] in window_days:
                received[sequence] = {**previous, "day": window_days[row["move_index"]]}
            continue
        row["day_declared"] = declared
        if not declared:
            row["day"] = window_days.get(row["move_index"], day)
        received[sequence] = row
    ledger.update(received)


def native_actions(state, phase, compiled):
    actions = {}
    for action, record in zip(state.legal_actions, compiled, strict=True):
        identifier = action.action_id
        if identifier not in tuple("01234567"):
            raise ValueError("Werewolf legal IDs must be exact single decimal digits")
        target = int(identifier)
        if (target in actions or (target == 7 and phase != "day_vote")
                or (target == 7 and record["kind"] != "abstain")
                or (target != 7 and (record["kind"] == "abstain" or record["target"] not in {None, target}))
                or ("action_id" in action.input and action.input["action_id"] != identifier)
                or ("session_id" in action.input and action.input["session_id"] != state.session_id)
                or ("state_version" in action.input and action.input["state_version"] != state.state_version)):
            raise ValueError("SDK action ID contradicts its phase, label or ownership")
        actions[target] = action
    return actions


def platform_observation(state, context, owner, messages, action_records, speech_remaining, window_days=None):
    """Compile authorized SDK facts, omitting legacy suspicion and all raw payloads."""
    if state.session_id != context.session_id or owner["seat"] != context.seat_position:
        raise ValueError("SLA observation changes assigned game or seat")
    raw = state.raw
    game = raw.get("game_state") or {}
    day = game.get("day")
    if type(day) is not int or day < 1:
        raise ValueError("SLA observation requires a started game round")
    visible_messages(owner["seat"], messages, state.new_messages, day, window_days)
    snapshot = SimpleNamespace(observation=state.observation, raw=raw, phase=state.phase,
                               legal_actions=state.legal_actions, new_messages=[])
    safe = compile_observation(snapshot, context, history={"owner": owner, "messages": list(messages.values())})
    engine_phase = safe["identity"]["phase"]
    status = "discussion" if state.phase == "messaging" else STATUS[engine_phase]
    phase = "discussion" if status == "discussion" else engine_phase
    actions = {} if status == "discussion" else native_actions(state, engine_phase, safe["legal_actions"])
    role = safe["identity"]["role"]
    alive = [seat in safe["alive"] for seat in range(7)]
    if not alive[owner["seat"]]:
        raise ValueError("A dead seat cannot produce a decision")
    history = {n: {"round": n, "discussion": []} for n in range(1, day + 1)}
    facts = safe["verified_facts"]
    private = []
    for message in sorted(messages.values(), key=lambda item: item["seq"]):
        if message["type"] != "chat":
            continue
        row = {"sender": message["sender"], "text": message["content"], "day": message["day"],
               "recipients": list(message["recipients"])}
        if row["recipients"]:
            private.append(row)
        else:
            history[row["day"]]["discussion"].append(row)
    votes = []
    for ballot in safe["prior_ballots"]:
        vote_day = ballot["day"]
        if vote_day not in history:
            raise ValueError("SDK vote history lies outside the observed game")
        counted = {int(voter): 7 if target is None else target for voter, target in ballot["votes"].items()}
        votes.append({"day": vote_day, "votes": counted, "eliminated": ballot["eliminated"]})
        history[vote_day]["votes"] = counted
    public_facts = {fact["subject"]: fact for fact in facts if fact["source"] == "public_engine"}
    deaths = []
    for item in game.get("dead") or []:
        seat = seat_from_name(item.get("player"), raw.get("players") or [])
        if seat in public_facts:
            cause, death_day = item.get("cause"), item.get("day")
            if cause not in {"vote", "night_kill", "resigned"} or death_day not in history:
                raise ValueError("Malformed publicly revealed death")
            deaths.append({"seat": seat, "role": ROLES[public_facts[seat]["role"]], "cause": cause,
                           "day": death_day})
            if cause == "night_kill":
                history[death_day]["night_death"] = seat
    partner = next((fact["subject"] for fact in facts if fact["source"] == "known_partner"), None)
    checks = {fact["subject"]: "wolf" if fact["alignment"] == "wolf" else "villager"
              for fact in facts if fact["source"] == "own_check"}
    no_elimination = 0
    for row in reversed(votes):
        if row["eliminated"] is not None:
            break
        no_elimination += 1
    view = {"owner": {"game_id": owner["session_hash"], "seat": owner["seat"]},
            "id": owner["seat"], "role": ROLES[role], "teammate": partner,
            "n_round": day, "phase": phase, "status": status, "alive": alive, "rules": "altruagent",
            "history": list(history.values()), "action_records": [dict(row) for row in action_records],
            "private_messages": private, "public_deaths": deaths, "investigations": checks,
            "vote_history": votes, "legal_actions": list(actions),
            "no_elimination_days": no_elimination}
    if status == "discussion":
        view["speech_remaining"] = speech_remaining
        view["private_recipients"] = [seat for seat, living in enumerate(alive) if living and seat != owner["seat"]]
    return view, actions
