import unittest
from collections import deque
from unittest.mock import patch

import numpy as np

from multiworld import build_environment, QLearningAgent, QLambdaAgent


class EnvironmentTests(unittest.TestCase):
    def test_invalid_move_does_not_change_state(self):
        env = build_environment()
        self.assertEqual(env.step(0), ((0, 0, 0), -10, False))

    def test_portals_are_bidirectional(self):
        env = build_environment()
        for world_id, world in enumerate(env.worlds):
            for position, (target_id, target_position) in world.holes.items():
                self.assertEqual(env.worlds[target_id].holes[target_position], (world_id, position))
        env.position = (4, 0)
        self.assertEqual(env.step(3), ((1, 0, 2), 0, False))
        env.position = (0, 1)
        self.assertEqual(env.step(3), ((0, 4, 1), 0, False))

    def test_dynamic_goal_switches_only_when_reached(self):
        env = build_environment(dynamic_goal=True)
        env.world_id, env.position = 2, (3, 4)
        self.assertEqual(env.step(1), ((2, 4, 4), 100, True))
        self.assertEqual(env.worlds[2].goal, (4, 0))
        env.reset()
        self.assertEqual(env.worlds[2].goal, (4, 0))

    def test_shortest_static_paths(self):
        # Breadth-first search over the actual environment transitions.
        for diagonals, expected in [(False, (19, 84)), (True, (10, 93))]:
            with self.subTest(diagonals=diagonals):
                env = build_environment(diagonals=diagonals)
                start = env.reset()
                queue = deque([(start, 0, 0)])
                visited = {start}
                result = None
                while queue and result is None:
                    state, distance, reward_sum = queue.popleft()
                    for action in env.ACTIONS:
                        env.world_id, row, col = state
                        env.position = (row, col)
                        next_state, reward, done = env.step(action)
                        if done:
                            result = (distance + 1, reward_sum + reward)
                            break
                        if next_state not in visited:
                            visited.add(next_state)
                            queue.append((next_state, distance + 1, reward_sum + reward))
                self.assertEqual(result, expected)


class AgentTests(unittest.TestCase):
    def test_qlearning_terminal_update_does_not_bootstrap(self):
        agent = QLearningAgent(build_environment(), learning_rate=0.1)
        state, terminal = (0, 0, 0), (2, 4, 4)
        agent.get_qvalues(terminal)[:] = 50
        agent.update(state, 1, 100, terminal, True)
        self.assertAlmostEqual(agent.get_qvalues(state)[1], 10)

    def test_qlambda_propagates_reward_and_clears_traces(self):
        agent = QLambdaAgent(build_environment(), learning_rate=0.1, discount_factor=0.95, trace_decay=0.8)
        first, second, terminal = (0, 0, 0), (0, 1, 0), (2, 4, 4)
        with patch.object(agent, 'select_action', return_value=0):
            agent.update(first, 1, 0, second, False)
        self.assertAlmostEqual(agent.e_traces[first][1], 0.95 * 0.8)
        agent.update(second, 0, 100, terminal, True)
        self.assertAlmostEqual(agent.get_qvalues(first)[1], 7.6)
        self.assertAlmostEqual(agent.get_qvalues(second)[0], 10)
        self.assertEqual(agent.e_traces, {})

    def test_softmax_is_stable_for_large_qvalues(self):
        for cls in (QLearningAgent, QLambdaAgent):
            agent = cls(build_environment(), method='softmax')
            state = agent.env.reset()
            agent.get_qvalues(state)[:] = np.array([10000, -10000, -10000, -10000])
            self.assertEqual(agent.select_action(state), 0)


if __name__ == '__main__':
    unittest.main()
