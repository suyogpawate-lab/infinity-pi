import unittest,tempfile
from pathlib import Path
from pi.pi_digits import compute_pi,digits
from pi.substrate import vector,weight
from pi.context import ContextStore
from pi.tools import calculator
from pi.feedback import record,audit
class Tests(unittest.TestCase):
 def test_pi(self):self.assertTrue(compute_pi(16).startswith('3.141592653589'));self.assertEqual(digits(0,4),'1415')
 def test_vector(self):self.assertEqual(vector(2,8),vector(2,8));self.assertEqual(weight(2,3),weight(2,3))
 def test_context(self):
  with tempfile.TemporaryDirectory() as d:
   s=ContextStore(d,256);s.add('hello science physics math '+('x'*600));self.assertTrue(s.search('physics'))
 def test_calc(self):self.assertEqual(calculator({'expression':'2*(3+4)'}),14)
 def test_feedback(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'pairs.jsonl';record(p,'q','a','b',verified=True);self.assertEqual(audit(p)['verified'],1)
if __name__=='__main__':unittest.main()
