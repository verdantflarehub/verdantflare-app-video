import os
from unittest import TestCase
from unittest.mock import patch

from app.channel_errors import ChannelError
from app.providers.quote_identity import budget_token


class QuoteIdentityTests(TestCase):
    def test_binding_must_be_complete(self):
        execution, dedicated = "e" * 32, "d" * 32
        for source in ("google-flow", "google", "grok"):
            prefix = source.upper().replace("-", "_")
            key, mode = prefix + "_VIDEO_BUDGET_TOKEN", prefix + "_BUDGET_MODE"
            with self.subTest(source=source), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(budget_token(source, execution), execution)
                os.environ[mode] = "shared"
                self.assertEqual(budget_token(source, execution), execution)
                os.environ[mode] = "dedicated"
                with self.assertRaises(ChannelError):
                    budget_token(source, execution)
                os.environ[key] = dedicated
                self.assertEqual(budget_token(source, execution), dedicated)
                os.environ[mode] = "shared"
                with self.assertRaises(ChannelError):
                    budget_token(source, execution)
                del os.environ[mode]
                with self.assertRaises(ChannelError):
                    budget_token(source, execution)
                os.environ[mode] = "dedicated"
                os.environ[key] = execution
                with self.assertRaises(ChannelError):
                    budget_token(source, execution)
