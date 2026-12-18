import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pipeline import rollback as rb

class RollbackTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.state = {"champion": "2", "previous": "1"}
        self.client.get_registered_model.return_value.aliases = self.state
        self.client.set_registered_model_alias.side_effect = (
            lambda name, alias, version: self.state.update({alias: version}))
        tags = dict(gate_decision = "PASS", gate_run_id = "gate", training_run_id = "train", model_uri = "models:/m-1")
        self.model = SimpleNamespace(tags = tags.copy(), status = "READY", run_id = "train", model_id = "m-1")
        self.client.get_model_version.return_value = self.model
        self.gate = Mock(return_value = tags)

    def apply(self):
        rb.rollback(self.client, self.gate, True, "2", "1")

    def test_preview(self):
        rb.rollback(self.client, self.gate)
        self.client.set_registered_model_alias.assert_not_called()

    def test_first_release(self):
        del self.state["previous"]
        rb.rollback(self.client, self.gate)
        with self.assertRaises(RuntimeError):
            self.apply()
        self.client.set_registered_model_alias.assert_not_called()

    def test_blocked(self):
        self.gate.return_value = None
        with self.assertRaises(RuntimeError):
            self.apply()
        self.client.set_registered_model_alias.assert_not_called()

    def test_wrong_run(self):
        self.model.run_id = "other"
        with self.assertRaises(RuntimeError):
            self.apply()
        self.client.set_registered_model_alias.assert_not_called()

    def test_stale_source(self):
        self.state["champion"] = "3"
        with self.assertRaises(RuntimeError):
            self.apply()
        self.client.set_registered_model_alias.assert_not_called()

    def test_approved(self):
        with patch.object(rb, "running", return_value = "sha"), patch.object(rb, "docker") as d, \
                patch.object(rb, "wait_ready") as ready:
            self.apply()
            self.assertEqual(self.state["champion"], "1")
            d.assert_called_once_with("compose", "restart", "api")
            ready.assert_called_once_with("sha", ("1", "train"))
            with self.assertRaises(RuntimeError):
                self.apply()
            self.client.set_registered_model_alias.assert_called_once()

    def test_recovery_after_failure(self):
        with patch.object(rb, "image", side_effect = ["new", "old"]), \
                patch.object(rb, "running", return_value = "new"), \
                patch.object(rb, "version", return_value = ("1", "run")), \
                patch.object(rb, "deploy", side_effect = [RuntimeError("failure"), None]) as deploy:
            with self.assertRaises(RuntimeError):
                rb.rehearsal(True)
            self.assertEqual([c.args[0] for c in deploy.call_args_list], ["v1", "v2"])
