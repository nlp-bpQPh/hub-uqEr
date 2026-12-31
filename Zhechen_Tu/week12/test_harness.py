import json
from pathlib import Path
from threading import Barrier
import unittest
from unittest.mock import Mock
from harness import dispatch, reconcile


def fake(messages):
    if len(messages) == 2:
        action = 'list_prs' if 'list_prs' in messages[0]['content'] else 'list_folders'
        return json.dumps({'action': action})
    return '{"missing":["week99"]}'


class Tests(unittest.TestCase):
    def test_overlap_and_reports(self):
        barrier = Barrier(2, timeout=3)

        def directory():
            barrier.wait()
            return ['week01']

        def reviews():
            barrier.wait()
            return [dict(week=f'week{i:02}', number=i, state=s)
                    for i, s in enumerate(['MERGED', 'OPEN', 'CLOSED'], 1)]

        run = dispatch(4, fake, dict(directory=directory, reviews=reviews))
        self.assertEqual([x['status'] for x in run['report']],
                         ['已合并', '待审批', '需复查', '未找到'])
        self.assertFalse(run['children']['reviews']['model_agrees'])
        self.assertNotIn('list_prs', str(run['children']['directory']['messages']))

    def test_timeout(self):
        run = dispatch(1, fake, dict(directory=Mock(side_effect=TimeoutError()), reviews=lambda: []))
        self.assertEqual(run['children']['reviews']['status'], 'ok')
        self.assertEqual(run['report'][0]['status'], '数据不完整')

    def test_wrong_tool(self):
        forbidden = Mock()
        result = dispatch(1, lambda _: '{"action":"list_prs"}',
                          dict(directory=forbidden, reviews=lambda: []))
        forbidden.assert_not_called()
        self.assertEqual(result['children']['directory']['status'], 'error')

    def test_recorded_run(self):
        saved = json.loads((Path(__file__).parent/'results/live.json').read_text())
        agents = saved['children']
        self.assertLess(max(c['started'] for c in agents.values()),
                        min(c['finished'] for c in agents.values()))
        for child in agents.values():
            self.assertEqual(child['status'], 'ok')
            self.assertEqual(len(child['messages']), 5)
            self.assertEqual(json.loads(child['messages'][2]['content'])['action'], child['allowed_tool'])
        weeks = [f'week{i:02}' for i in range(1, saved['through']+1)]
        self.assertEqual(reconcile(weeks, agents), saved['report'])


if __name__ == '__main__':
    unittest.main()
