"""Adapter contracts: model providers are optional; this core performs no media generation."""
class AdapterRegistry:
 def __init__(self):self.adapters={}
 def register(self,kind,adapter):self.adapters[kind]=adapter
 def available(self):return sorted(self.adapters)
 def invoke(self,kind,payload,**kwargs):
  if kind not in self.adapters:raise RuntimeError(f'{kind} adapter not installed/configured')
  return self.adapters[kind](payload,**kwargs)

SUPPORTED_CONTRACTS=['vision','image_generation','audio','video_understanding','video_generation','search','code_execution']
