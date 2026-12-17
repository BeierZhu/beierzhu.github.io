// Add benchmark shortcuts to the text-only benchmark article's existing TOC.
(() => {
  const content = document.getElementById("markdown-content");
  const toc = document.getElementById("table-of-contents");
  if (!content || !toc) return;

  const headings = [...content.querySelectorAll("h2[id], h3[id]")];
  const sections = new Map();

  // Section headings: accent number plus a link back to the contents.
  content.querySelectorAll("h2[id]").forEach((heading) => {
    const match = heading.textContent.trim().match(/^(\d+(?:\.\d+)*)\.?\s+(.*)$/);
    if (!match) return;
    const number = document.createElement("span");
    number.className = "benchmark-section-num";
    number.textContent = match[1];
    const back = document.createElement("a");
    back.className = "benchmark-back-to-toc";
    back.href = "#table-of-contents";
    back.textContent = "↑ 目录";
    heading.replaceChildren(number, match[2], back);
  });
  content.querySelectorAll(".benchmark-data-row .benchmark-citation-toggle").forEach((button) => {
    const heading = headings.filter((candidate) =>
      candidate.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING
    ).pop();
    if (!heading) return;
    const citationId = button.getAttribute("aria-controls");
    if (!citationId) return;
    button.id = button.id || citationId.replace(/-citation$/, "") + "-benchmark";
    const name = button.cloneNode(true);
    // The production minifier does not accept the ?. operator.
    const year = name.querySelector(".benchmark-publication-year");
    if (year) year.remove();
    const entry = { id: button.id, name: name.textContent.trim() };
    if (!sections.has(heading.id)) sections.set(heading.id, []);
    sections.get(heading.id).push(entry);
  });

  toc.querySelectorAll('a[href^="#"]').forEach((link) => {
    const entries = sections.get(decodeURIComponent(link.hash.slice(1)));
    if (!entries || !entries.length) {
      // A parent section (its sub-sections hold the benchmarks): number only.
      const parent = link.textContent.trim().match(/^(\d+(?:\.\d+)*)\.?\s+(.*)$/);
      const item = link.closest("li");
      if (parent && item && item.querySelector("ul")) {
        const number = document.createElement("span");
        number.className = "benchmark-toc-num";
        number.textContent = parent[1];
        link.classList.add("benchmark-toc-parent");
        link.replaceChildren(number, parent[2]);
      }
      return;
    }
    const row = link.closest("li");
    row.classList.add("benchmark-toc-row");
    // Split "1. Title" into an accent number and the section name.
    const match = link.textContent.trim().match(/^(\d+(?:\.\d+)*)\.?\s+(.*)$/);
    link.classList.add("benchmark-toc-section");
    if (match) {
      const number = document.createElement("span");
      number.className = "benchmark-toc-num";
      number.textContent = match[1];
      link.replaceChildren(number, match[2]);
    }
    const names = document.createElement("span");
    names.className = "benchmark-toc-names";
    entries.forEach((entry) => {
      const shortcut = document.createElement("a");
      shortcut.href = "#" + entry.id;
      shortcut.textContent = entry.name;
      names.append(shortcut);
    });
    link.after(names);
  });
})();
