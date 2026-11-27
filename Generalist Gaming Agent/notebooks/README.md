# Submission notebooks

One notebook per submitted iteration, named `vN_<name>.ipynb`, matching the `vN_<name>.py` agent in the parent folder.

Each notebook: attaches the competition dataset and any model weights or wheels, writes the agent with `%%writefile /kaggle/working/agent.py`, and ends with:

```python
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
server = GGAInferenceServer()
server.run()
```
