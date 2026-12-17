(() => {
  let runtimePromise;

  function loadRuntime(container) {
    if (window.AttaChartPreview) return Promise.resolve(window.AttaChartPreview);
    if (runtimePromise) return runtimePromise;

    runtimePromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = container.dataset.runtimeUrl;
      script.integrity = container.dataset.runtimeIntegrity;
      script.crossOrigin = "anonymous";
      const timer = setTimeout(() => {
        script.remove();
        reject(new Error("Chart runtime load timed out"));
      }, 15000);
      script.onload = () => {
        clearTimeout(timer);
        if (window.AttaChartPreview) resolve(window.AttaChartPreview);
        else reject(new Error("Chart runtime did not initialize"));
      };
      script.onerror = () => {
        clearTimeout(timer);
        script.remove();
        reject(new Error("Chart runtime failed to load"));
      };
      document.head.append(script);
    }).catch((error) => {
      runtimePromise = null;
      throw error;
    });

    return runtimePromise;
  }

  function chartTheme() {
    return document.documentElement.dataset.theme === "dark" ? "AttaDark" : "AttaLight";
  }

  document.querySelectorAll(".benchmark-performance-row").forEach((row) => {
    row.querySelectorAll("[data-benchmark-chart]").forEach((container) => {
    const status = container.closest(".benchmark-performance-panel")
      .querySelector(".benchmark-performance-status");
    const data = JSON.parse(document.getElementById(container.dataset.chartData).textContent);
    const valueKey = container.dataset.chartValueKey || "em";
    const metric = container.dataset.chartMetric || "EM";
    const valueSuffix = container.dataset.chartValueSuffix ?? "%";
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
      status.hidden = false;
      status.textContent = "正在加载图表…";

      pending = (async () => {
        const runtime = await loadRuntime(container);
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
        });
        handle.setTheme(chartTheme());
        status.hidden = true;
      })().catch((error) => {
        console.error("Benchmark chart failed:", error);
        status.hidden = false;
        status.textContent = "图表加载失败，请收起后重试。模型 " + metric + "：" +
          data.map((item) => item.model + " " +
            (displayKey && item[displayKey] != null ? item[displayKey] :
              (decimals !== undefined ? Number(item[valueKey]).toFixed(Number(decimals)) :
                (Number.isInteger(item[valueKey]) ? item[valueKey].toFixed(1) : String(item[valueKey])))) + valueSuffix).join("；");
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
