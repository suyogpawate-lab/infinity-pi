"""Tool registry and conservative executor. Commands are allow-listed; shell is never invoked."""
import subprocess,shlex
class ToolRegistry:
 def __init__(self):self._tools={}
 def register(self,name,fn,description=''):
  if not name.isidentifier():raise ValueError('tool name must be identifier')
  self._tools[name]=(fn,description)
 def list(self):return [{'name':n,'description':d} for n,(f,d) in self._tools.items()]
 def call(self,name,args):
  if name not in self._tools:raise KeyError('tool not registered')
  return self._tools[name][0](args)

def calculator(args):
 """Small safe arithmetic calculator via AST whitelist."""
 import ast,operator
 ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow,ast.Mod:operator.mod,ast.USub:operator.neg}
 tree=ast.parse(str(args.get('expression','')),mode='eval')
 def ev(n):
  if isinstance(n,ast.Expression):return ev(n.body)
  if isinstance(n,ast.Constant) and type(n.value) in (int,float):return n.value
  if isinstance(n,ast.BinOp) and type(n.op) in ops:return ops[type(n.op)](ev(n.left),ev(n.right))
  if isinstance(n,ast.UnaryOp) and type(n.op) in ops:return ops[type(n.op)](ev(n.operand))
  raise ValueError('unsupported expression')
 return ev(tree)

def register_defaults(reg):reg.register('calculator',calculator,'Evaluate basic arithmetic expressions safely.')
