(() => {
  const charts = [...document.querySelectorAll(".benchmark-performance-row [data-benchmark-chart]")];
  if (!charts.length) return;

  const scriptLoads = new Map();

  // Load each script once per page. A later request reuses the in-flight or
  // finished load; a failed load is forgotten so the next attempt retries.
  function loadScript(url, integrity, globalName) {
    if (window[globalName]) return Promise.resolve(window[globalName]);
    if (!scriptLoads.has(url)) {
      const load = new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = url;
        script.integrity = integrity;
        script.crossOrigin = "anonymous";
        script.onload = () => {
          if (window[globalName]) resolve(window[globalName]);
          else reject(new Error(globalName + " did not initialize"));
        };
        script.onerror = () => {
          script.remove();
          reject(new Error("Failed to load " + url));
        };
        document.head.append(script);
      });
      load.catch(() => scriptLoads.delete(url));
      scriptLoads.set(url, load);
    }
    return scriptLoads.get(url);
  }

  // The Atta runtime styles every chart; native-layout charts also draw with
  // the chart engine. Download both in parallel rather than one after the other.
  function loadLibraries(container) {
    const runtime = loadScript(container.dataset.runtimeUrl, container.dataset.runtimeIntegrity, "AttaChartPreview");
    const engine = container.dataset.chartLayout === "overlap" ?
      loadScript(container.dataset.chartEngineUrl, container.dataset.chartEngineIntegrity, "echarts") :
      null;
    return Promise.all([runtime, engine]);
  }

  function withTimeout(promise, ms, message) {
    let timer;
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error(message)), ms);
    });
    return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
  }

  function whenIdle(callback) {
    if ("requestIdleCallback" in window) requestIdleCallback(callback, { timeout: 2000 });
    else setTimeout(callback, 200);
  }

  function chartTheme() {
    return document.documentElement.dataset.theme === "dark" ? "AttaDark" : "AttaLight";
  }

  let chartRequested = false;

  // Atta.render forces square bar tops. For a chart that sets
  // data-chart-bar-radius, redraw each bar's path with rounded top corners,
  // including after the chart redraws for a resize, theme change or animation.
  const plainBar = /^M([-\d.e]+)[ ,]([-\d.e]+)l([\d.e]+)[ ,]0l0[ ,]-([\d.e]+)l-[\d.e]+[ ,]0Z$/;

  function roundBarTops(container, radius) {
    const apply = () => {
      container.querySelectorAll("svg path").forEach((path) => {
        const match = plainBar.exec(path.getAttribute("d") || "");
        if (!match) return;
        const width = Number(match[3]);
        const height = Number(match[4]);
        // Skip the 12 px legend markers and anything too small to be a bar.
        if (width < 16 || height < 2) return;
        const r = Math.min(radius, height, width / 2);
        path.setAttribute("d", "M" + match[1] + " " + match[2] + "l" + width + " 0l0 -" + (height - r) +
          "a" + r + " " + r + " 0 0 0 -" + r + " -" + r + "l-" + (width - 2 * r) + " 0a" + r + " " + r + " 0 0 0 -" + r + " " + r + "Z");
      });
    };
    new MutationObserver(apply).observe(container, {
      subtree: true, childList: true, attributes: true, attributeFilter: ["d"],
    });
    apply();
  }

  // The browser's first chart drawing is several times slower than later ones.
  // Draw one chart off-screen and discard it, so the first chart a reader opens
  // draws as quickly as the rest. Atta.render is not rehearsed: it would also
  // install Atta's own font for every chart on the page.
  async function rehearse(container, runtime, engine) {
    if (chartRequested || !engine || !window.renderBenchmarkOverlapChart) return;
    const stage = document.createElement("div");
    stage.setAttribute("aria-hidden", "true");
    stage.style.cssText = "position:fixed;left:-10000px;top:0;width:640px;height:430px;visibility:hidden;pointer-events:none;";
    document.body.append(stage);
    try {
      const handle = await window.renderBenchmarkOverlapChart({
        el: stage,
        data: JSON.parse(document.getElementById(container.dataset.chartData).textContent),
        builder: window[container.dataset.chartBuilder],
        theme: chartTheme(),
        runtime,
        engine,
      });
      handle.dispose();
    } finally {
      stage.remove();
    }
  }

  // Fetch and initialize the chart libraries in the background so that opening
  // a chart only has to draw it.
  let warmedUp = false;
  function warmUp() {
    if (warmedUp) return;
    warmedUp = true;
    const container = charts.find((chart) => chart.dataset.chartLayout === "overlap") || charts[0];
    loadLibraries(container)
      .then(([runtime, engine]) => whenIdle(() => rehearse(container, runtime, engine).catch(() => {})))
      .catch(() => {
        // Opening a chart retries the download and reports any failure.
      });
  }

  function scheduleWarmUp() {
    const connection = navigator.connection;
    if (connection && (connection.saveData || /2g$/.test(connection.effectiveType || ""))) return;
    let scheduled = false;
    const schedule = () => {
      if (scheduled) return;
      scheduled = true;
      whenIdle(warmUp);
    };
    // Let the page's own content finish first, so the chart libraries neither
    // compete with it for bandwidth nor hold back the load event.
    if (document.readyState === "complete") schedule();
    else {
      window.addEventListener("load", schedule, { once: true });
      // Do not wait indefinitely for a stalled third-party resource.
      setTimeout(schedule, 10000);
    }
  }

  document.querySelectorAll(".benchmark-performance-toggle").forEach((button) => {
    // Pointing at or focusing a chart button starts the download immediately.
    button.addEventListener("pointerenter", warmUp, { once: true });
    button.addEventListener("focus", warmUp, { once: true });
  });
  scheduleWarmUp();

  document.querySelectorAll(".benchmark-performance-row").forEach((row) => {
    row.querySelectorAll("[data-benchmark-chart]").forEach((container) => {
    const status = container.closest(".benchmark-performance-panel")
      .querySelector(".benchmark-performance-status");
    const data = JSON.parse(document.getElementById(container.dataset.chartData).textContent);
    const valueKey = container.dataset.chartValueKey || "em";
    const metric = container.dataset.chartMetric || "EM";
    const secondaryValueKey = container.dataset.chartSecondaryValueKey;
    const secondaryMetric = container.dataset.chartSecondaryMetric || "Secondary";
    // The production minifier does not accept the ?? operator.
    const valueSuffix = container.dataset.chartValueSuffix !== undefined ? container.dataset.chartValueSuffix : "%";
    const displayKey = container.dataset.chartDisplayKey;
    const decimals = container.dataset.chartDecimals;
    let handle;
    let pending;

    function showChart() {
      if (row.hidden) return;
      if (handle) {
        // A hidden table row reports zero dimensions. Rebuild the chart's
        // layout after the reopened row has regained its visible dimensions.
        requestAnimationFrame(() => {
          if (!row.hidden && handle) handle.update(data);
        });
        return;
      }
      if (pending) return;
      chartRequested = true;
      status.hidden = false;
      status.textContent = "正在加载图表…";

      pending = (async () => {
        // The timeout limits this attempt only; the download keeps going, and
        // reopening the chart reuses it.
        const [runtime, engine] = await withTimeout(loadLibraries(container), 15000, "Chart libraries load timed out");
        await new Promise(requestAnimationFrame);
        if (row.hidden) return;
        const renderChart = container.dataset.chartLayout === "overlap" ?
          window.renderBenchmarkOverlapChart : runtime.render;
        handle = await renderChart({
          el: container,
          data,
          builder: window[container.dataset.chartBuilder],
          theme: chartTheme(),
          runtime,
          engine,
        });
        if (container.dataset.chartBarRadius) roundBarTops(container, Number(container.dataset.chartBarRadius));
        handle.setTheme(chartTheme());
        status.hidden = true;
      })().catch((error) => {
        console.error("Benchmark chart failed:", error);
        status.hidden = false;
        status.textContent = "图表加载失败，请收起后重试。模型 " + metric + "：" +
          data.map((item) => {
            const primary = displayKey && item[displayKey] != null ? item[displayKey] :
              (decimals !== undefined ? Number(item[valueKey]).toFixed(Number(decimals)) :
                (Number.isInteger(item[valueKey]) ? item[valueKey].toFixed(1) : String(item[valueKey])));
            const secondary = secondaryValueKey && item[secondaryValueKey] != null ?
              "；" + secondaryMetric + " " + Number(item[secondaryValueKey]).toFixed(Number(decimals || 2)) : "";
            return item.model + " " + primary + valueSuffix + secondary;
          }).join("；");
      }).finally(() => {
        pending = null;
      });
    }

    row.addEventListener("benchmark:toggle", (event) => {
      if (event.detail.open) showChart();
    });

    new MutationObserver(() => {
      if (handle) handle.setTheme(chartTheme());
    }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    });
  });
})();
