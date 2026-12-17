// Display a trailing publication year below the benchmark name.
document.querySelectorAll(".benchmark-citation-toggle").forEach((button) => {
  const text = button.lastChild;
  if (!text || text.nodeType !== Node.TEXT_NODE) return;
  const match = text.textContent.match(/ (\(\d{4}(?:\/\d{4})?\))$/);
  if (!match) return;

  const year = document.createElement("span");
  year.className = "benchmark-publication-year";
  year.textContent = match[1];
  text.textContent = text.textContent.slice(0, -match[0].length) + " ";
  button.append(year);
});

// Keep existing sample content with its benchmark's details, after the reference
// and explanatory text, rather than exposing a second disclosure control.
document.querySelectorAll(".benchmark-examples-toggle").forEach((button) => {
  const benchmarkRow = button.closest("tr");
  // The production minifier does not accept the ?. operator.
  const nameButton = benchmarkRow && benchmarkRow.querySelector(".benchmark-citation-toggle");
  const citationRow = nameButton && document.getElementById(nameButton.getAttribute("aria-controls"));
  const exampleRow = document.getElementById(button.getAttribute("aria-controls"));
  const detailCell = citationRow && citationRow.querySelector("td");
  const exampleCell = exampleRow && exampleRow.querySelector("td");
  if (!detailCell || !exampleCell) return;

  const examples = document.createElement("section");
  examples.className = "benchmark-inline-examples";
  examples.setAttribute("aria-label", nameButton.textContent.trim() + " 样例");
  const heading = document.createElement("div");
  heading.className = "benchmark-inline-examples-heading";
  const label = document.createElement("b");
  label.textContent = "样例";
  heading.append(label);
  const content = document.createElement("div");
  content.className = "benchmark-inline-examples-content";
  content.append(...exampleCell.childNodes);
  examples.append(heading, content);
  detailCell.append(examples);
  exampleRow.remove();
  button.remove();
  nameButton.title = "展开或收起详细信息与样例";
});

document.querySelectorAll(".benchmark-citation-toggle, .benchmark-datasets-toggle, .benchmark-performance-toggle").forEach((button) => {
  const detailRow = document.getElementById(button.getAttribute("aria-controls"));
  if (!detailRow) return;

  button.addEventListener("click", () => {
    detailRow.hidden = !detailRow.hidden;
    button.setAttribute("aria-expanded", String(!detailRow.hidden));
    detailRow.dispatchEvent(new CustomEvent("benchmark:toggle", { detail: { open: !detailRow.hidden } }));
  });
});
