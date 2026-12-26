import random
import tempfile
import unittest
from pathlib import Path

from agent import QLearningAgent


class TestQLearningAgent(unittest.TestCase):
    def test_perspective_canonicalization(self):
        agent = QLearningAgent()
        # Same situation seen from O's perspective should match X's mirrored view.
        state_as_o = (1, 0, -1, 0, 0, 0, 0, 0, 0)
        canonical = (-1, 0, 1, 0, 0, 0, 0, 0, 0)
        agent.q[(canonical, 1)] = 0.75
        self.assertAlmostEqual(agent.q_value(state_as_o, 1, player=-1), 0.75)
        self.assertAlmostEqual(agent.q_value(state_as_o, 1, player=1), 0.0)

    def test_greedy_action_is_best(self):
        agent = QLearningAgent(epsilon=1.0, seed=0)
        state = (0,) * 9
        q = {(state, 2): 0.1, (state, 4): 0.9, (state, 6): 0.3}
        agent.q.update(q)
        action = agent.choose_action(state, [2, 4, 6], player=1, explore=False)
        self.assertEqual(action, 4)

    def test_explore_uses_epsilon(self):
        agent = QLearningAgent(epsilon=1.0, seed=1)
        state = (0,) * 9
        agent.q[(state, 0)] = 1.0
        legal = [0, 1, 2, 3]
        # With epsilon=1.0 the choice is random, so it should not always be 0.
        picks = {agent.choose_action(state, legal, explore=True)
                 for _ in range(50)}
        self.assertGreater(len(picks), 1)

    def test_update_terminal(self):
        agent = QLearningAgent(alpha=0.5, gamma=0.9)
        state = (0,) * 9
        agent.update(state, 4, reward=1.0, next_state=state,
                     next_legal=[], player=1, done=True)
        self.assertAlmostEqual(agent.q_value(state, 4), 0.5)

    def test_update_bootstraps(self):
        agent = QLearningAgent(alpha=0.5, gamma=0.9)
        state = (0,) * 9
        next_state = (0, 0, 0, 0, 1, 0, 0, 0, 0)
        agent.q[(next_state, 0)] = 1.0
        agent.update(state, 4, reward=0.0, next_state=next_state,
                     next_legal=[0, 2], player=1, done=False)
        self.assertAlmostEqual(agent.q_value(state, 4), 0.5 * 0.9 * 1.0)

    def test_epsilon_decay_floor(self):
        agent = QLearningAgent(epsilon=0.05, epsilon_min=0.03,
                               epsilon_decay=0.5)
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.03)

    def test_save_and_load(self):
        agent = QLearningAgent(alpha=0.2, gamma=0.8, epsilon=0.1)
        agent.q[((0,) * 9, 4)] = 0.42
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pkl"
            agent.save(path)
            loaded = QLearningAgent.load(path)
        self.assertAlmostEqual(loaded.q_value((0,) * 9, 4), 0.42)
        self.assertEqual(loaded.alpha, 0.2)
        self.assertEqual(loaded.gamma, 0.8)
        self.assertEqual(loaded.epsilon, 0.1)

    def test_empty_legal_actions_raises(self):
        agent = QLearningAgent()
        with self.assertRaises(ValueError):
            agent.choose_action((0,) * 9, [], player=1)


if __name__ == "__main__":
    unittest.main()
