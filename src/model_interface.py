import ollama

class ModelInterface:
  def __init__(self, host="http://localhost:11434"):
    self.client = ollama.Client(host)
  
  def getAnswer(self, model, content, temperature, top_p, num_ctx=1024, num_predict=350):
    options = {
      "num_ctx": num_ctx,
      "num_predict": num_predict,
    }

    if temperature is not None:
      options["temperature"] = float(temperature)
    if top_p is not None:
      options["top_p"] = float(top_p)

    resp = self.client.chat(
      model=model,
      messages=[{"role": "user", "content": f"{content}"}],
      options=options if options else None,
    )

    return resp["message"]["content"]
  
  