import unittest

from data.pipeline import add_features, generate_synthetic_prices
from environments.trading_env import TradingEnv


class TestTradingEnvSmoke(unittest.TestCase):
    def test_env_reset_and_step(self):
        df = add_features(generate_synthetic_prices(n_steps=200, seed=7))
        env = TradingEnv(df)
        obs, info = env.reset()
        self.assertEqual(obs.shape[0], env.observation_space.shape[0])
        self.assertIn("equity", info)

        next_obs, reward, terminated, truncated, step_info = env.step(1)
        self.assertEqual(next_obs.shape[0], env.observation_space.shape[0])
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIn("equity", step_info)


if __name__ == "__main__":
    unittest.main()
