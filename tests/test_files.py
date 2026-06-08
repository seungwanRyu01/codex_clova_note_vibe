import tempfile
import unittest
from pathlib import Path

from stt_transcriber.files import collect_input_files, parse_formats, plan_output_paths


class FilePolicyTests(unittest.TestCase):
    def test_parse_formats_deduplicates_and_preserves_order(self):
        self.assertEqual(parse_formats("txt,json,txt"), ("txt", "json"))

    def test_single_file_outputs_next_to_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "meeting.m4a"
            source.write_bytes(b"audio")

            plan = plan_output_paths(source, ("txt", "json"))

            self.assertEqual(plan.action, "write")
            self.assertEqual(plan.paths["txt"], Path(tmpdir) / "meeting.txt")
            self.assertEqual(plan.paths["json"], Path(tmpdir) / "meeting.json")

    def test_output_dir_overrides_input_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "meeting.wav"
            output_dir = Path(tmpdir) / "transcripts"
            source.write_bytes(b"audio")

            plan = plan_output_paths(source, ("txt",), output_dir=output_dir)

            self.assertEqual(plan.paths["txt"], output_dir / "meeting.txt")

    def test_collect_folder_inputs_uses_supported_extensions_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.mp3").write_bytes(b"audio")
            (root / "b.txt").write_text("nope", encoding="utf-8")
            (root / "nested").mkdir()
            (root / "nested" / "c.wav").write_bytes(b"audio")

            files = collect_input_files(root, recursive=False)

            self.assertEqual(files, [root / "a.mp3"])

    def test_collect_folder_inputs_can_recurse(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.mp3").write_bytes(b"audio")
            (root / "nested").mkdir()
            (root / "nested" / "c.wav").write_bytes(b"audio")

            files = collect_input_files(root, recursive=True)

            self.assertEqual(files, [root / "a.mp3", root / "nested" / "c.wav"])

    def test_skip_when_any_selected_output_exists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "meeting.m4a"
            source.write_bytes(b"audio")
            (Path(tmpdir) / "meeting.json").write_text("{}", encoding="utf-8")

            plan = plan_output_paths(source, ("txt", "json"), on_conflict="skip")

            self.assertEqual(plan.action, "skip")

    def test_rename_finds_available_suffix_for_all_selected_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "meeting.m4a"
            source.write_bytes(b"audio")
            (Path(tmpdir) / "meeting.txt").write_text("", encoding="utf-8")
            (Path(tmpdir) / "meeting.1.json").write_text("{}", encoding="utf-8")

            plan = plan_output_paths(source, ("txt", "json"), on_conflict="rename")

            self.assertEqual(plan.paths["txt"], Path(tmpdir) / "meeting.2.txt")
            self.assertEqual(plan.paths["json"], Path(tmpdir) / "meeting.2.json")


if __name__ == "__main__":
    unittest.main()
