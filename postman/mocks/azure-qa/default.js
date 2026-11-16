// Transport contract exercise; does not simulate model reasoning.
const http = require("http");
http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://localhost");
  res.setHeader("Content-Type", "application/json");
  if (req.method !== "POST" || url.pathname !== "/openai/deployments/test/chat/completions") {
    res.writeHead(501); res.end(JSON.stringify({ error: { message: "Endpoint not modeled" } })); return;
  }
  let body = req.body;
  if (!body) {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    body = JSON.parse(raw);
  }
  const content = body.messages?.find(m => m.role === "user")?.content;
  const request = JSON.parse(content?.find(c => c.type === "text")?.text || "{}");
  if (request.question === "simulate failure") {
    res.writeHead(503); res.end(JSON.stringify({ error: { message: "Simulated outage" } })); return;
  }
  const image = content?.some(c => c.type === "image_url" && c.image_url?.url?.startsWith("data:image/png;base64,"));
  const evidence = request.evidence?.[0];
  if (!image || !evidence || body.response_format?.type !== "json_object") {
    res.writeHead(400); res.end(JSON.stringify({ error: { message: "Expected image and evidence" } })); return;
  }
  res.writeHead(200);
  res.end(JSON.stringify({ choices: [{ finish_reason: "stop", message: { role: "assistant", content: JSON.stringify({ answer: "Source image received [" + evidence.id + "]", citation_ids: [evidence.id] }) } }] }));
}).listen(process.env.PORT || 4011);
