import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from zhitu.protocol import project, ORDER, GENERATION
from zhitu.point_protocol import parse_point, geometry
from zhitu.compass_parser import process_judgment
from zhitu.io import resolve_image
from zhitu.report import summarize


class ProtocolTests(unittest.TestCase):
    def test_only_final_answer_is_projected(self):
        self.assertEqual(project('The correct result is4.</think><answer>5</answer>'), ('5', True))
        self.assertEqual(project('unfinished reasoning says4'), ('', False))
        self.assertEqual(project('done</think><answer>4'), ('', False))
        self.assertEqual(project('done</think>4'), ('4', True))
        self.assertEqual(project('done</think><answer>1</answer><answer>2</answer>'), ('2', True))

    def test_gui_uses_normalized_coordinates_and_original_geometry(self):
        point = parse_point('click(x=500, y=250)')
        self.assertEqual(point, (500., 250.))
        self.assertTrue(geometry(point, [90, 40, 20, 20], [200, 200]))
        self.assertFalse(geometry(point, [0, 0, 1, 1], [200, 200]))
        self.assertIsNone(parse_point('the answer is in the top left'))
        self.assertIsNone(parse_point('click(200,200);click(300,300)'))
        self.assertTrue(geometry((-1., -1.), [0, 0, 0, 0], [200, 200]))
        self.assertFalse(geometry((0., 0.), [0, 0, 0, 0], [200, 200]))

    def test_official_judge_parser_preserved(self):
        for verdict in ['A', 'B', 'C']:
            self.assertEqual(process_judgment(verdict), verdict)
            self.assertEqual(process_judgment('Final Judgment: \\boxed{' + verdict + '}'), verdict)
        self.assertEqual(process_judgment(''), '')

    def test_image_path_cannot_escape_data_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data';root.mkdir()
            image = root / 'image.png';image.write_bytes(b'example')
            self.assertEqual(resolve_image(root, 'image.png'), image.resolve())
            with self.assertRaises(ValueError):
                resolve_image(root, '../outside.png')

    def test_complete_denominator_and_cycle_diagnostic(self):
        questions = [];records = []
        for i in range(22964):
            source = ORDER[i % len(ORDER)]
            row = dict(id=str(i), source=source, unit_id=str(i), label='zhitu', language='zh',
                       model='frozen-model', correct=True, output_tokens=10, finish_reason='stop')
            questions.append({'id': str(i), 'source': source})
            records.append(row)
        result = summarize(records, questions)
        self.assertEqual(result['means']['all_15'], 100.)
        with self.assertRaises(AssertionError):
            summarize(records[:-1], questions)
        with self.assertRaises(AssertionError):
            summarize(records[:-1] + [records[0]], questions)

    def test_recorded_generation_budget(self):
        self.assertEqual(GENERATION['max_tokens'], 16384)
        self.assertEqual(GENERATION['temperature'], 0)
        self.assertEqual(GENERATION['stop_token_ids'], [248044, 248046])


if __name__ == '__main__':
    unittest.main()
