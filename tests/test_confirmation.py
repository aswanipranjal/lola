import subprocess
import unittest

import lola.confirmation as confirmation


class NativeMacOSConfirmationTest(unittest.TestCase):
    def test_returns_true_when_send_button_is_clicked(self):
        original_run = confirmation._run
        try:
            confirmation._run = lambda argv: subprocess.CompletedProcess(
                argv,
                0,
                stdout="button returned:Send",
                stderr="",
            )

            self.assertTrue(confirmation.native_macos_confirmation("Send it?"))
        finally:
            confirmation._run = original_run

    def test_returns_false_when_dialog_is_cancelled(self):
        original_run = confirmation._run
        try:
            confirmation._run = lambda argv: subprocess.CompletedProcess(
                argv,
                1,
                stdout="",
                stderr="User canceled.",
            )

            self.assertFalse(confirmation.native_macos_confirmation("Send it?"))
        finally:
            confirmation._run = original_run


if __name__ == "__main__":
    unittest.main()
