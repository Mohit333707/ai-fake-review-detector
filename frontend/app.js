const reviewEl = document.getElementById("review");
const resultEl = document.getElementById("result");
const verdictEl = document.getElementById("verdict");
const fillEl = document.getElementById("fill");
const detailEl = document.getElementById("detail");

async function check() {
  const text = reviewEl.value.trim();
  if (text.length < 3) { alert("Please paste a review first."); return; }
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await res.json();
  resultEl.classList.remove("hidden");
  const isFake = data.label === "fake";
  verdictEl.textContent = isFake ? "FAKE review" : "GENUINE review";
  verdictEl.className = isFake ? "fake" : "genuine";
  fillEl.style.width = Math.round(data.fake_probability * 100) + "%";
  fillEl.style.background = isFake ? "#d63031" : "#00b894";
  detailEl.textContent = `${data.verdict} Fake probability: ${data.fake_probability} (confidence ${data.confidence}).`;
}

document.getElementById("check").addEventListener("click", check);
document.getElementById("tryFake").addEventListener("click", async () => {
  const ex = await (await fetch("/examples")).json();
  reviewEl.value = ex.fake[0];
});
document.getElementById("tryReal").addEventListener("click", async () => {
  const ex = await (await fetch("/examples")).json();
  reviewEl.value = ex.genuine[0];
});

fetch("/info").then(r => r.json()).then(d => {
  document.getElementById("info").textContent =
    `Model: ${d.model} | Trained on ${d.dataset_size} reviews | Hold-out accuracy: ${d.holdout_accuracy} (small demo dataset)`;
});
