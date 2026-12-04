from copy import deepcopy
import numpy as np


class WerewolfEnvironment(object):

    def __init__(self):
        self.n_player = 7
        self.n_werewolf = 2
        self.n_seer = 1
        self.n_doctor = 1
        self.n_villager = 3
        self.roles = np.array(
            ["Werewolf" for _ in range(self.n_werewolf)] +
            ["Seer" for _ in range(self.n_seer)] +
            ["Doctor" for _ in range(self.n_doctor)] +
            ["Villager" for _ in range(self.n_villager)]
        )

    def reset(self):
        """
        Returns:
            obs: List[Union[None, List[Dict]]]
                list of observations, length is n_player.
                obs[i] is None if player[i] does not act in this step.
                otherwise obs[i] is a list of dict.

                e.g., obs[0] = {
                    "id": 0,
                    "role": "Seer",
                    "teammate": None,
                    "n_round": 2,
                    "status": "night" / "discussion" / "voting",
                    "alive": [True, False, False, True, True, True, True],
                    "history": [
                        {
                            "night": "you saw player_1 is a Werewolf.",
                            "announcement": "player_2 was killed last night.",
                            "dicussion": [
                                "player_0 said: \"...\"",
                                ...,
                                "player_6 said: \"...\"",
                            ],
                            "voting": "player_1 had the most votes and was eliminated...",
                        },
                        ...
                    ],
                }
        """
        # assign roles
        self.roles = np.random.permutation(self.roles)
        self.alive = np.ones(self.n_player, dtype=bool)

        # reset game
        self.round = "night"
        self.phase = "all"
        self.n_round = 1
        self.kill_target = None
        self.see_target = None
        self.save_target = None

        # init history and info
        self.histories = [[{}] for _ in range(self.n_player)]
        self.info = [
            {f"player_{idx}": role for idx, role in enumerate(self.roles)}, 
            {"night": [], "announcement": None, "discussion": [], "voting": None},
        ]
         
        return self.generate_obs()

    def step(self, actions):
        """
        Args:
            actions: List[Union[None, int, str]]
                list of actions, length is n_player.
                actions[i] is None if player[i] does not act in the previous step.
                otherwise actions[i] is an int or a string.
        Returns:
            obs: List[Union[None, List[Dict]]]
                list of observations, length is n_player.
                obs[i] is None if player[i] does not act in this step.
                otherwise obs[i] is a list of dict.
            rewards: np.array
            dones: np.array
            info: List[str]
        """
        if self.round == "night":
            rewards = np.zeros(self.n_player)
            # get actions
            for role, action in zip(self.roles, actions):
                if action is None:
                    continue
                if role == "Werewolf":
                    self.kill_target = action
                elif role == "Seer":
                    self.see_target = action
                elif role == "Doctor":
                    self.save_target = action

            if self.phase == "all" and np.sum(self.roles[self.alive] == "Werewolf") == 2:
                # continue to get the next werewolf's action if more than one werewolf left
                self.phase = "next"
            else:
                # add actions to history and info
                for idx in range(self.n_player):
                    if (not self.alive[idx]) or (self.roles[idx] == "Villager"):
                        continue
                    if self.roles[idx] == "Werewolf":
                        if np.sum(self.roles[self.alive] == "Werewolf") > 1:
                            secret_action = f"you and your teamamte chose to kill player_{self.kill_target}."
                        else:
                            secret_action = f"you chose to kill player_{self.kill_target}."
                        info = f"player_{idx} chose to kill player_{self.kill_target}."
                        self.histories[idx][-1]["night"] = secret_action
                    elif self.roles[idx] == "Seer":
                        if self.roles[self.see_target] == "Werewolf":
                            rewards[self.roles == "Seer"] += 1
                            rewards[self.roles == "Werewolf"] -= 1
                            secret_action = f"you saw player_{self.see_target} is a Werewolf."
                            info = f"player_{idx} saw player_{self.see_target} is a Werewolf."
                        else:
                            secret_action = f"you saw player_{self.see_target} is not a Werewolf."
                            info = f"player_{idx} saw player_{self.see_target} is not a Werewolf."
                        self.histories[idx][-1]["night"] = secret_action
                    elif self.roles[idx] == "Doctor":
                        secret_action = f"you chose to save player_{self.save_target}."
                        info = f"player_{idx} chose to save player_{self.save_target}."
                        self.histories[idx][-1]["night"] = secret_action
                    self.info[-1]["night"].append(info)

                # apply actions
                if self.kill_target != self.save_target:
                    rewards[self.roles != "Werewolf"] -= 5
                    rewards[self.roles == "Werewolf"] += 5
                    self.alive[self.kill_target] = False
                    announcement = f"player_{self.kill_target} was killed last night."
                else:
                    rewards[self.roles == "Doctor"] += 5
                    rewards[self.roles == "Werewolf"] -= 5
                    announcement = f"no player was killed last night."

                # add announcement to history and info
                for idx in range(self.n_player):
                    if self.alive[idx] or (idx == self.kill_target):
                        self.histories[idx][-1]["announcement"] = announcement
                self.info[-1]["announcement"] = announcement

                # continue to the day round discussison phase
                self.round = "day"
                self.phase = "discussion"
                self.speaker = np.argmax(self.alive)
                for idx in range(self.n_player):
                    if self.alive[idx]:
                        self.histories[idx][-1]["discussion"] = []

        elif self.round == "day" and self.phase == "discussion":
            rewards = np.zeros(self.n_player)
            # add discussion to obs and info
            self_discussion = f"you said: \"{actions[self.speaker]}\""
            discussion = f"player_{self.speaker} said: \"{actions[self.speaker]}\""
            info = f"player_{self.speaker} ({self.roles[self.speaker]}) said: \"{actions[self.speaker]}\""
            for idx in range(self.n_player):
                if idx == self.speaker:
                    self.histories[idx][-1]["discussion"].append(self_discussion)
                elif self.alive[idx]:
                    self.histories[idx][-1]["discussion"].append(discussion)
            self.info[-1]["discussion"].append(info)

            # check if discussion end
            n_left = np.sum(self.alive[self.speaker + 1:])
            if n_left > 0:
                self.speaker += np.argmax(self.alive[self.speaker + 1:]) + 1
            else:
                self.phase = "voting"

        elif self.round == "day" and self.phase == "voting":
            rewards = np.zeros(self.n_player)
            # count votes
            n_vote = np.zeros(self.n_player + 1)
            voter_list = [[] for _ in range(self.n_player + 1)]
            for idx, action in enumerate(actions):
                if action is None:
                    continue
                n_vote[action] += 1
                voter_list[action].append(f"player_{idx}")

            # get voting result
            if np.max(n_vote[:-1]) == 0:
                # all players choose not to vote
                voting = f"no player was eliminated."
            else:
                voting_idx = np.random.choice(np.where(n_vote[:-1] == np.max(n_vote[:-1]))[0])
                if self.roles[voting_idx] == "Werewolf":
                    rewards[self.roles != "Werewolf"] += 5
                    rewards[self.roles == "Werewolf"] -= 5
                else:
                    rewards[self.roles != "Werewolf"] -= 5
                    rewards[self.roles == "Werewolf"] += 5
                self.alive[voting_idx] = False
                voting = f"player_{voting_idx} had the most votes and was eliminated."

            # add voting to obs and info
            for idx in range(self.n_player):
                if n_vote[idx] > 0:
                    voters = ", ".join(voter_list[idx])
                    voting += f" {voters} voted for player_{idx}."
            if n_vote[-1] > 0:
                voters = ", ".join(voter_list[-1])
                voting += f" {voters} chose not to vote."
            for idx in range(self.n_player):
                if self.alive[idx]:
                    self.histories[idx][-1]["voting"] = voting
            self.info[-1]["voting"] = voting

            # continue to the next night round
            self.round = "night"
            self.phase = "all"
            self.n_round += 1
            self.kill_target = None
            self.see_target = None
            self.save_target = None
            self.info.append({"night": [], "announcement": None, "discussion": [], "voting": None})
            for idx in range(self.n_player):
                if self.alive[idx]:
                    self.histories[idx].append({})

        # check if game is over
        alive_werewolf = np.sum(self.roles[self.alive] == "Werewolf")
        alive_villager = np.sum(self.roles[self.alive] != "Werewolf")
        if alive_werewolf == alive_villager:
            # the Werewolves win the game
            rewards = 100 * (2 * (self.roles == "Werewolf") - 1)
            dones = np.ones(self.n_player, dtype=bool)
            self.info.append({"winning": "the Werewolves win the game."})
        elif alive_werewolf == 0:
            # the Villagers win the game       
            rewards = 100 * (2 * (self.roles != "Werewolf") - 1)
            dones = np.ones(self.n_player, dtype=bool)
            self.info.append({"winning": "the Villagers win the game."})
        else:
            # game continues
            dones = (self.alive == False)

        return self.generate_obs(), rewards, dones, deepcopy(self.info)

    def generate_obs(self):
        obs = [None for _ in range(self.n_player)]
        all_werewolves = np.where(self.roles == "Werewolf")[0]
        if self.round == "night" and self.phase == "all":
            # first alive Werewolf, Seer, and Doctor
            werewolf_idx = np.argmax(self.alive * (self.roles == "Werewolf"))
            for idx in range(self.n_player):
                if (not self.alive[idx]) or (self.roles[idx] == "Villager"):
                    continue
                if (self.roles[idx] == "Werewolf") and (idx != werewolf_idx):
                    continue
                teammate = all_werewolves[all_werewolves != werewolf_idx][0] if self.roles[idx] == "Werewolf" else None
                obs[idx] = {
                    "id": idx,
                    "role": self.roles[idx],
                    "teammate": teammate,
                    "n_round": self.n_round,
                    "status": "night",
                    "alive": deepcopy(self.alive),
                    "history": deepcopy(self.histories[idx]),
                }
        elif self.round == "night" and self.phase == "next":
            # next Werewolf
            idx = np.where(self.roles == "Werewolf")[0][1]
            teammate = all_werewolves[all_werewolves != idx][0]
            history = deepcopy(self.histories[idx])
            history[-1]["night"] = f"your teammate proposed to kill player_{self.kill_target}."
            obs[idx] = {
                "id": idx,
                "role": self.roles[idx],
                "teammate": teammate,
                "n_round": self.n_round,
                "status": "night",
                "alive": deepcopy(self.alive),
                "history": history,
            }
        elif self.round == "day" and self.phase == "discussion":
            # current speaker
            idx = self.speaker
            teammate = all_werewolves[all_werewolves != idx][0] if self.roles[idx] == "Werewolf" else None
            obs[idx] = {
                "id": idx,
                "role": self.roles[idx],
                "teammate": teammate,
                "n_round": self.n_round,
                "status": "discussion",
                "alive": deepcopy(self.alive),
                "history": deepcopy(self.histories[idx]),
            }
        elif self.round == "day" and self.phase == "voting":
            # alive players
            for idx in range(self.n_player):
                if not self.alive[idx]:
                    continue
                teammate = all_werewolves[all_werewolves != idx][0] if self.roles[idx] == "Werewolf" else None
                obs[idx] = {
                    "id": idx,
                    "role": self.roles[idx],
                    "teammate": teammate,
                    "n_round": self.n_round,
                    "status": "voting",
                    "alive": deepcopy(self.alive),
                    "history": deepcopy(self.histories[idx]),
                }
        else:
            raise NotImplementedError

        return obs
