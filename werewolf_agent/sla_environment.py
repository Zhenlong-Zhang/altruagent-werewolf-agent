"""Pinned SLA reference environment and an explicitly separate AltruAgent rules adapter.

Only observations, never the audit ``info`` or engine roles, enter the language frontend.
The reference engine is MIT zelaix/SLA c81f4500; see vendor/SOURCES.md.
"""
from contextlib import contextmanager
from copy import deepcopy
import random
import re

ROLES = ("Werewolf", "Seer", "Doctor", "Villager")
PASS = "__PASS__"


def _distribution(rules):
    return ["Werewolf", "Werewolf", "Seer", *(["Doctor"] if rules == "source" else []),
            *(["Villager"] * (3 if rules == "source" else 4))]


class SLAEnvironment:
    def __init__(self, seed=0, rules="altruagent", reward_mode="source", max_rounds=12,
                 discussion_passes=1):
        if rules not in {"source", "altruagent"} or reward_mode not in {"source", "paper"}:
            raise ValueError("Explicit source/altruagent rules and source/paper rewards required")
        if max_rounds < 3 or discussion_passes not in range(1, 6):
            raise ValueError("Invalid episode or discussion budget")
        self.seed, self.rules, self.reward_mode = seed, rules, reward_mode
        self.max_rounds, self.discussion_passes = max_rounds, discussion_passes
        self.rng = random.Random(seed)
        self.source = None
        if rules == "source":
            import numpy as np
            from .vendor.sla_environment_original import WerewolfEnvironment
            self.source = WerewolfEnvironment()
            self.np_state = np.random.RandomState(seed).get_state()

    @contextmanager
    def _source_rng(self):
        import numpy as np
        old = np.random.get_state()
        np.random.set_state(self.np_state)
        try:
            yield
        finally:
            self.np_state = np.random.get_state()
            np.random.set_state(old)

    def reset(self, roles=None):
        if roles is not None and sorted(roles) != sorted(_distribution(self.rules)):
            raise ValueError("Roles do not match the selected rules")
        self.tick, self.day, self.terminal, self.winner = 0, 1, False, None
        self.knowledge = [{} for _ in range(7)]
        self.votes, self.messages, self.deaths, self.vote_history = {}, [], [], []
        self.action_records = [[] for _ in range(7)]
        self.no_elimination_days = 0
        self.terminated_speakers = set()
        if self.source is not None:
            import numpy as np
            with self._source_rng():
                raw = self.source.reset()
                if roles is not None:
                    self.source.roles = np.array(roles)
                    self.source.info[0] = {f"player_{i}": r for i, r in enumerate(roles)}
                    raw = self.source.generate_obs()
            self._sync_source()
            return self._convert_source(raw)
        assigned = list(roles) if roles is not None else _distribution(self.rules)
        if roles is None:
            self.rng.shuffle(assigned)
        self.roles, self.alive = tuple(assigned), [True] * 7
        self.histories = [[{}] for _ in range(7)]
        self.phase, self.kill_target = "night_seer", None
        return self.observations()

    def _sync_source(self):
        self.roles = tuple(str(r) for r in self.source.roles)
        self.alive = [bool(x) for x in self.source.alive]
        self.day = int(self.source.n_round)
        self.phase = ("night_wolf" if self.source.round == "night" else
                      "discussion" if self.source.phase == "discussion" else "day_vote")

    def _convert_source(self, raw):
        result = []
        for seat, item in enumerate(raw):
            if item is None:
                result.append(None)
                continue
            row = deepcopy(item)
            row["id"], row["n_round"] = int(row["id"]), int(row["n_round"])
            row["role"] = str(row["role"])
            row["teammate"] = None if row["teammate"] is None else int(row["teammate"])
            row["alive"] = [bool(x) for x in row["alive"]]
            if row["status"] == "night":
                row["phase"] = {"Werewolf": "night_wolf", "Seer": "night_seer", "Doctor": "night_doctor"}[row["role"]]
            else:
                row["phase"] = "discussion" if row["status"] == "discussion" else "day_vote"
            row["legal_actions"] = self._legal(seat, row["phase"])
            row["rules"] = self.rules
            row["private_messages"] = []
            row["action_records"] = deepcopy(self.action_records[seat])
            self._structured_history(row, seat)
            # Source reveals check alignment in private history, not all hidden roles.
            for entry in row["history"]:
                text = entry.get("night", "")
                for target, negation in re.findall(r"you saw player_(\d) is (not )?a Werewolf", text):
                    self.knowledge[seat][int(target)] = "villager" if negation else "wolf"
            row["investigations"] = dict(self.knowledge[seat])
            result.append(row)
        return result

    def _legal(self, seat, phase):
        living = [i for i, alive in enumerate(self.alive) if alive]
        if phase == "discussion":
            return []
        if phase == "day_vote":
            return [i for i in living if i != seat] + [7]
        if phase == "night_wolf":
            return [i for i in living if self.roles[i] != "Werewolf"]
        if phase == "night_seer":
            return [i for i in living if i != seat]
        if phase == "night_doctor":
            return living
        raise ValueError("Unknown phase")

    def _active(self):
        if self.terminal:
            return []
        if self.phase == "discussion":
            return [self.speaker]
        if self.phase == "day_vote":
            return [i for i, alive in enumerate(self.alive) if alive]
        target_role = "Werewolf" if self.phase == "night_wolf" else "Seer"
        return [i for i, role in enumerate(self.roles) if self.alive[i] and role == target_role]

    def observations(self):
        if self.terminal:
            return [None] * 7
        if self.source is not None:
            return self._convert_source(self.source.generate_obs())
        active = set(self._active())
        result = [None] * 7
        for seat in active:
            partner = next((i for i, r in enumerate(self.roles) if r == "Werewolf" and i != seat), None)
            result[seat] = {
                "id": seat, "role": self.roles[seat],
                "teammate": partner if self.roles[seat] == "Werewolf" else None,
                "n_round": self.day, "phase": self.phase,
                "status": "discussion" if self.phase == "discussion" else "voting" if self.phase == "day_vote" else "night",
                "alive": list(self.alive), "history": deepcopy(self.histories[seat]),
                "legal_actions": self._legal(seat, self.phase), "rules": self.rules,
                "private_messages": deepcopy([m for m in self.messages if m["recipients"] and
                                               (seat == m["sender"] or seat in m["recipients"])]),
                "investigations": dict(self.knowledge[seat]),
                "action_records": deepcopy(self.action_records[seat]),
                "dead": deepcopy(self.deaths), "vote_history": deepcopy(self.vote_history),
            }
            self._structured_history(result[seat], seat)
        return result

    def _structured_history(self, observation, seat):
        for day, item in enumerate(observation["history"], 1):
            item["round"] = day
            records = [row for row in self.action_records[seat] if row["day"] == day and row["phase"].startswith("night")]
            item["secret_target"] = records[-1]["target"] if records else None
            match = re.search(r"player_(\d).*was killed", item.get("announcement", ""), re.I)
            item["night_death"] = int(match[1]) if match else None
            votes = {}
            for voter, target in re.findall(r"player_(\d) voted for player_(\d)", item.get("voting", "")):
                votes[int(voter)] = int(target)
            for voter in re.findall(r"player_(\d) abstained", item.get("voting", "")):
                votes[int(voter)] = 7
            # Original source uses lists of voters followed by "voted for".
            for voters, target in re.findall(r"((?:player_\d(?:, )?)+) voted for player_(\d)", item.get("voting", "")):
                for voter in re.findall(r"player_(\d)", voters):
                    votes[int(voter)] = int(target)
            item["votes"] = votes
            item["discussion"] = [
                {"speaker": seat, "text": match[1]} if isinstance(entry, str)
                and (match := re.fullmatch(r'you said:\s*"(.*)"', entry, re.S)) else entry
                for entry in item.get("discussion", [])]

    def _message(self, sender, text, recipients=()):
        if type(sender) is not int or sender not in range(7):
            raise ValueError("Invalid sending seat")
        if not isinstance(text, str) or not text.strip() or len(text.split()) > 50:
            raise ValueError("Discussion must contain 1–50 words")
        if not self.alive[sender]:
            raise ValueError("Dead players cannot send messages")
        if sender in self.terminated_speakers or sum(row["sender"] == sender and row["day"] == self.day for row in self.messages) >= 5:
            raise ValueError("Discussion turn or message budget has ended")
        recipients = list(recipients)
        if len(recipients) > 1 or any(type(r) is not int or r not in range(7) or r == sender or not self.alive[r] for r in recipients):
            raise ValueError("A private message requires one other living recipient")
        row = {"id": len(self.messages), "sender": sender, "recipients": recipients,
               "text": text, "day": self.day}
        self.messages.append(row)
        for seat in range(7):
            if self.alive[seat] and (not recipients or seat == sender or seat in recipients):
                self.histories[seat][-1].setdefault("discussion", []).append(
                    f"player_{sender} {'privately ' if recipients else ''}said: {text}")

    def send_private(self, sender, recipient, text):
        if self.rules != "altruagent" or self.terminal or self.phase != "discussion":
            raise ValueError("Private communication requires a live platform discussion")
        self._message(sender, text, [recipient])

    def _record_action(self, seat, phase, action):
        self.action_records[seat].append({"day": self.day, "phase": phase, "target": action})

    def _terminal_check(self):
        wolves = sum(alive and role == "Werewolf" for alive, role in zip(self.alive, self.roles))
        town = sum(self.alive) - wolves
        self.winner = "village" if wolves == 0 else "wolf" if wolves >= town or self.no_elimination_days >= 3 else None
        self.terminal = self.winner is not None

    def _death(self, target, cause, events):
        self.alive[target] = False
        death = {"seat": target, "role": self.roles[target], "cause": cause, "day": self.day}
        self.deaths.append(death)
        events.append(dict(type="death", **death))

    def _faction(self, rewards, wolf, town):
        for i, role in enumerate(self.roles):
            rewards[i] += wolf if role == "Werewolf" else town

    def _dawn(self, rewards, events):
        if self.kill_target is not None:
            self._death(self.kill_target, "night_kill", events)
            self._faction(rewards, 5., -5.)
            announcement = f"player_{self.kill_target} ({self.roles[self.kill_target]}) was killed last night."
        else:
            announcement = "No player was killed last night."
        for seat in range(7):
            self.histories[seat][-1]["announcement"] = announcement
        self._terminal_check()
        if not self.terminal:
            self.phase, self.speaker, self.speech_round = "discussion", next(i for i, a in enumerate(self.alive) if a), 0
            self.terminated_speakers = set()

    def step(self, actions):
        if self.terminal or not isinstance(actions, (list, tuple)) or len(actions) != 7:
            raise ValueError("Expected seven actions for a live game")
        if self.source is not None:
            return self._step_source(actions)
        active = self._active()
        for seat in range(7):
            if seat not in active and actions[seat] is not None:
                raise ValueError("Inactive player supplied an action")
            if seat in active and self.phase != "discussion":
                if type(actions[seat]) is not int or actions[seat] not in self._legal(seat, self.phase):
                    raise ValueError("Illegal game action")
        phase = self.phase
        rewards, events = [0.] * 7, []
        if phase == "night_wolf":
            for seat in active:
                self._record_action(seat, phase, actions[seat])
            self.kill_target = min(actions[seat] for seat in active)
            self.phase = "night_seer"
            if not any(self.alive[i] and r == "Seer" for i, r in enumerate(self.roles)):
                self._dawn(rewards, events)
        elif phase == "night_seer":
            for seat in active:
                target = actions[seat]
                alignment = "wolf" if self.roles[target] == "Werewolf" else "villager"
                self.knowledge[seat][target] = alignment
                self._record_action(seat, phase, target)
                self.histories[seat][-1]["night"] = f"you saw player_{target} is {'a' if alignment == 'wolf' else 'not a'} Werewolf."
                events.append({"type": "investigation", "seat": seat, "target": target, "alignment": alignment})
                if alignment == "wolf":
                    amount = 2. if self.reward_mode == "paper" else 1.
                    rewards[seat] += amount
                    for i, role in enumerate(self.roles):
                        if role == "Werewolf":
                            rewards[i] -= amount
            self._dawn(rewards, events)
        elif phase == "discussion":
            speech = actions[self.speaker]
            if speech == PASS:
                self.terminated_speakers.add(self.speaker)
            else:
                if isinstance(speech, dict):
                    self._message(self.speaker, speech["text"], speech.get("recipients", []))
                else:
                    self._message(self.speaker, speech)
            next_seats = [i for i in range(self.speaker + 1, 7) if self.alive[i] and i not in self.terminated_speakers]
            if next_seats:
                self.speaker = next_seats[0]
            elif self.speech_round + 1 < self.discussion_passes and any(alive and i not in self.terminated_speakers for i, alive in enumerate(self.alive)):
                self.speech_round += 1
                self.speaker = next(i for i, alive in enumerate(self.alive) if alive and i not in self.terminated_speakers)
            else:
                self.phase = "day_vote"
        elif phase == "day_vote":
            votes = {seat: actions[seat] for seat in active}
            counts = {target: sum(value == target for value in votes.values()) for target in range(7)}
            highest = max(counts.values())
            leaders = [target for target, count in counts.items() if count == highest and count > 0]
            victim = leaders[0] if len(leaders) == 1 else None
            for seat in active:
                self._record_action(seat, phase, votes[seat])
                if self.reward_mode == "paper" and votes[seat] != 7:
                    good = self.roles[votes[seat]] == "Werewolf"
                    rewards[seat] += 1. if good else -1.
                    for wolf, role in enumerate(self.roles):
                        if role == "Werewolf":
                            rewards[wolf] += -1. if good else 1.
            if victim is not None:
                self._death(victim, "vote", events)
                wolf_out = self.roles[victim] == "Werewolf"
                self._faction(rewards, -5. if wolf_out else 5., 5. if wolf_out else -5.)
                self.no_elimination_days = 0
            else:
                self.no_elimination_days += 1
            result = {"day": self.day, "votes": votes, "eliminated": victim}
            self.vote_history.append(result)
            events.append(dict(type="vote", **result))
            text = "; ".join(f"player_{seat} {'abstained' if target == 7 else 'voted for player_' + str(target)}" for seat, target in votes.items())
            if victim is not None:
                text += f". player_{victim} ({self.roles[victim]}) was eliminated."
            else:
                text += ". No player was eliminated."
            for seat in range(7):
                self.histories[seat][-1]["voting"] = text
            self._terminal_check()
            if not self.terminal:
                self.day += 1
                for history in self.histories:
                    history.append({})
                self.kill_target, self.phase = None, "night_wolf"
        else:
            raise ValueError("Unknown environment phase")
        self.tick += 1
        truncated = not self.terminal and self.day > self.max_rounds
        if self.terminal:
            terminal = [100. if (r == "Werewolf") == (self.winner == "wolf") else -100. for r in self.roles]
            rewards = [x + y for x, y in zip(rewards, terminal)] if self.reward_mode == "paper" else terminal
            events.append({"type": "terminal", "winner": self.winner})
        return self.observations(), rewards, self.terminal, {"events": events, "winner": self.winner,
                "tick": self.tick, "truncated": truncated, "roles": self.roles, "rules": self.rules}

    def _step_source(self, actions):
        raw = self.source.generate_obs()
        visible = self._convert_source(raw)
        for seat, row in enumerate(visible):
            if row is None:
                if actions[seat] is not None:
                    raise ValueError("Inactive source player supplied an action")
            elif row["status"] != "discussion":
                if type(actions[seat]) is not int or actions[seat] not in row["legal_actions"]:
                    raise ValueError("Illegal source action")
            elif not isinstance(actions[seat], str):
                raise ValueError("Source discussion requires public text")
        for seat, row in enumerate(visible):
            if row is not None and row["status"] != "discussion":
                self._record_action(seat, row["phase"], actions[seat])
        before_alive, before_roles, before_day = list(self.alive), self.roles, self.day
        voting = self.source.round == "day" and self.source.phase == "voting"
        before_round = self.source.round
        with self._source_rng():
            native_actions = ["" if a == PASS else a for a in actions]
            next_obs, rewards, dones, _ = self.source.step(native_actions)
        self.tick += 1
        self._sync_source()
        wolves = sum(a and r == "Werewolf" for a, r in zip(self.alive, self.roles))
        self.winner = "village" if wolves == 0 else "wolf" if wolves >= sum(self.alive) - wolves else None
        self.terminal = self.winner is not None
        rewards = [float(r) for r in rewards]
        if self.reward_mode == "paper":
            rewards = [0.] * 7
            if before_round == "night" and self.source.round == "day":
                target = self.source.see_target
                if target is not None and before_roles[target] == "Werewolf":
                    for seat, role in enumerate(before_roles):
                        if role == "Seer" and before_alive[seat]:
                            rewards[seat] += 2.
                        elif role == "Werewolf":
                            rewards[seat] -= 2.
                if self.source.kill_target != self.source.save_target:
                    self._faction(rewards, 5., -5.)
                else:
                    for seat, role in enumerate(before_roles):
                        if role == "Doctor":
                            rewards[seat] += 5.
                        elif role == "Werewolf":
                            rewards[seat] -= 5.
            if voting:
                victim = next((i for i in range(7) if before_alive[i] and not self.alive[i]), None)
                if victim is not None:
                    good = before_roles[victim] == "Werewolf"
                    self._faction(rewards, -5. if good else 5., 5. if good else -5.)
                for seat, target in enumerate(actions):
                    if target is not None and target != 7:
                        good = before_roles[target] == "Werewolf"
                        rewards[seat] += 1. if good else -1.
                        for wolf, role in enumerate(before_roles):
                            if role == "Werewolf":
                                rewards[wolf] += -1. if good else 1.
            if self.terminal:
                rewards = [value + (100. if (role == "Werewolf") == (self.winner == "wolf") else -100.)
                           for value, role in zip(rewards, before_roles)]
        events = [{"type": "death", "seat": seat, "cause": "vote" if voting else "night_kill", "day": before_day}
                  for seat in range(7) if before_alive[seat] and not self.alive[seat]]
        return ([None] * 7 if self.terminal else self._convert_source(next_obs)), rewards, self.terminal, {"events": events,
            "winner": self.winner, "tick": self.tick, "truncated": not self.terminal and self.day > self.max_rounds,
            "roles": self.roles, "rules": self.rules}
