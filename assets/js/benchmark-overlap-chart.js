// Keep Atta's theme/layout, but restore the intentional wide/narrow overlay.
// This path is opt-in; existing benchmark charts continue using Atta.render.
(() => {
  let enginePromise;

  function loadEngine(container) {
    if (window.echarts) return Promise.resolve(window.echarts);
    if (enginePromise) return enginePromise;
    enginePromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = container.dataset.chartEngineUrl;
      script.integrity = container.dataset.chartEngineIntegrity;
      script.crossOrigin = "anonymous";
      const timer = setTimeout(() => fail("Chart engine load timed out"), 15000);
      function fail(message) {
        clearTimeout(timer);
        script.remove();
        reject(new Error(message));
      }
      script.onload = () => {
        clearTimeout(timer);
        if (window.echarts) resolve(window.echarts);
        else fail("Chart engine did not initialize");
      };
      script.onerror = () => fail("Chart engine failed to load");
      document.head.append(script);
    }).catch((error) => {
      enginePromise = null;
      throw error;
    });
    return enginePromise;
  }

  window.renderBenchmarkOverlapChart = async ({ el, data, builder, theme, runtime }) => {
    const engine = await loadEngine(el);
    const chart = engine.init(el, null, { renderer: "svg" });
    let currentData = data;
    let currentTheme = theme;

    function draw() {
      const source = builder(currentData);
      const option = runtime.optimizeAttaChart(source, currentTheme).option;
      // Native ECharts does not implement Atta's automatic title/footer layout.
      // The optimizer freezes its title array; replace it, never mutate entries.
      option.title = [
        { ...option.title[0], left: 12, top: 4 },
        {
          ...option.title[1],
          left: 12,
          top: Math.max(0, el.clientHeight - 28),
          bottom: undefined,
          textStyle: { ...option.title[1].textStyle, width: el.clientWidth - 32 },
        },
      ];
      option.legend = { ...option.legend, left: 12, top: 58 };
      option.grid = { left: 44, right: 20, top: 104, bottom: 78 };
      option.yAxis.axisLabel = {
        ...option.yAxis.axisLabel,
        formatter: source.yAxis.axisLabel.formatter,
        padding: 0,
        margin: 10,
        align: "right",
        verticalAlign: "middle",
        width: undefined,
      };
      option.series = option.series.map((series, index) => {
        const original = source.series[index];
        return {
          ...series,
          barWidth: original.barWidth,
          barMaxWidth: undefined,
          barGap: source.series[1].barGap,
          showBackground: false,
          itemStyle: original.itemStyle,
          label: { ...series.label, position: "top", formatter: original.label.formatter },
          labelLayout(params) {
            if (index === 0 && source.series[1].data[params.dataIndex] != null) {
              return {
                x: params.rect.x + params.rect.width / 4 - 3,
                y: params.rect.y - 7,
                align: "right",
                verticalAlign: "bottom",
                hideOverlap: true,
              };
            }
            return { hideOverlap: true };
          },
          emphasis: { focus: "none" },
        };
      });
      chart.setOption(option, true);
      chart.resize();
    }

    try {
      draw();
    } catch (error) {
      chart.dispose();
      throw error;
    }
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(el);
    return {
      update(nextData) {
        currentData = nextData;
        draw();
      },
      setTheme(nextTheme) {
        if (nextTheme === currentTheme) return;
        currentTheme = nextTheme;
        draw();
      },
      dispose() {
        observer.disconnect();
        chart.dispose();
      },
    };
  };
})();
