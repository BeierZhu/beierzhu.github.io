// Add benchmark shortcuts to the text-only benchmark article's existing TOC.
(() => {
  const content = document.getElementById("markdown-content");
  const toc = document.getElementById("table-of-contents");
  if (!content || !toc) return;

  const headings = [...content.querySelectorAll("h2[id], h3[id]")];
  const sections = new Map();
  content.querySelectorAll(".benchmark-data-row .benchmark-citation-toggle").forEach((button) => {
    const heading = headings.filter((candidate) =>
      candidate.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING
    ).pop();
    if (!heading) return;
    const citationId = button.getAttribute("aria-controls");
    if (!citationId) return;
    button.id = button.id || citationId.replace(/-citation$/, "") + "-benchmark";
    const name = button.cloneNode(true);
    name.querySelector(".benchmark-publication-year")?.remove();
    const entry = { id: button.id, name: name.textContent.trim() };
    if (!sections.has(heading.id)) sections.set(heading.id, []);
    sections.get(heading.id).push(entry);
  });

  toc.querySelectorAll('a[href^="#"]').forEach((link) => {
    const entries = sections.get(decodeURIComponent(link.hash.slice(1)));
    if (!entries?.length) return;
    const names = document.createElement("span");
    names.className = "benchmark-toc-names";
    names.append("：");
    entries.forEach((entry, index) => {
      if (index) names.append(", ");
      const shortcut = document.createElement("a");
      shortcut.href = "#" + entry.id;
      shortcut.textContent = entry.name;
      names.append(shortcut);
    });
    link.after(names);
  });
})();
