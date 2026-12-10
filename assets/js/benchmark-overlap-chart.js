// Keep Atta's theme, but restore the intentional same-position bar overlay.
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

    // Optional baselines (data-random-baseline / data-human-baseline / data-expert-baseline):
    // dashed horizontal lines; gray for random guessing and average humans, dark for experts.
    function addHumanBaselines(option, source) {
      const human = parseFloat(el.dataset.humanBaseline);
      const expert = parseFloat(el.dataset.expertBaseline);
      const random = parseFloat(el.dataset.randomBaseline);
      const lines = [];
      const dark = currentTheme === "AttaDark";
      if (!isNaN(human)) lines.push({ name: "Human", value: human, color: dark ? "#8A8A8A" : "#BDBDBD", text: dark ? "#A8A8A8" : "#8A8A8A" });
      if (!isNaN(random)) lines.push({ name: "Random (" + random + ")", value: random, hideLabel: true, color: dark ? "#8A8A8A" : "#BDBDBD", text: dark ? "#A8A8A8" : "#8A8A8A" });
      if (!isNaN(expert)) lines.push({ name: "Expert", value: expert, color: dark ? "#F2F2F2" : "#3A3A3A", text: dark ? "#F2F2F2" : "#3A3A3A" });
      if (!lines.length) return;
      const barNames = option.series.map((series) => series.name).filter(Boolean);
      const legendBase = option.legend && option.legend.show !== false ? option.legend : {};
      option.legend = {
        textStyle: { color: dark ? "#CFCFCF" : "#555555", fontSize: 11 },
        ...legendBase,
        show: true,
        left: 12,
        top: 58,
        data: [...(source.legend ? source.legend.data : barNames), ...lines.map((line) => line.name)],
      };
      lines.forEach((line) => {
        option.series.push({
          name: line.name,
          type: "line",
          data: [],
          silent: true,
          lineStyle: { color: line.color, width: 2, type: "dashed" },
          itemStyle: { color: line.color },
          symbol: "none",
          markLine: {
            silent: true,
            symbol: "none",
            animation: false,
            lineStyle: { color: line.color, width: 2, type: "dashed" },
            label: {
              show: !line.hideLabel,
              position: "insideStartTop",
              formatter: line.name + " " + Math.round(line.value),
              color: line.text,
              fontSize: 11,
            },
            data: [{ yAxis: line.value }],
          },
        });
      });
      if (option.yAxis.max == null) {
        const values = source.series.flatMap((series) => series.data).filter((v) => v != null);
        option.yAxis.max = Math.ceil(Math.max(...values, ...lines.map((l) => l.value)) / 10) * 10;
      }
    }

    function draw() {
      const source = builder(currentData);
      const option = runtime.optimizeAttaChart(source, currentTheme).option;
      // Native ECharts does not implement Atta's automatic title layout.
      option.title = [{ ...option.title[0], left: 12, top: 4 }];
      option.legend = option.legend ?
        { ...option.legend, left: 12, top: 58 } :
        { show: false };
      option.grid = { left: 44, right: 20, top: 104, bottom: 78 };
      // Single-series Atta output marks x labels/ticks as onZero, which places
      // category names inside the plot. Keep them below the x axis.
      option.xAxis = {
        ...option.xAxis,
        axisLabel: { ...option.xAxis.axisLabel, onZero: false, inside: false },
        axisTick: { ...option.xAxis.axisTick, onZero: false, inside: false },
      };
      option.yAxis.axisLabel = {
        ...option.yAxis.axisLabel,
        formatter: source.yAxis.axisLabel.formatter,
        padding: 0,
        margin: 10,
        align: "right",
        verticalAlign: "middle",
        width: undefined,
      };
      const paired = source.series[1] ? source.series[1].data : [];
      option.series = option.series.map((series, index) => {
        const original = source.series[index];
        const label = { ...series.label, position: "top", formatter: original.label.formatter };
        return {
          ...series,
          // Equal widths with a -100% gap keep both bars centred on the x tick.
          data:
            index === 0
              ? original.data.map((value, i) =>
                  paired[i] == null
                    ? value
                    : // The front bar's top sits inside the taller bar; label it inside.
                      { value, label: { position: "insideTop", distance: 6, color: "#FFFFFF" } }
                )
              : original.data,
          barWidth: original.barWidth,
          barMaxWidth: undefined,
          barGap: source.series[1] ? source.series[1].barGap : undefined,
          z: original.z,
          showBackground: false,
          itemStyle: original.itemStyle,
          label,
          labelLayout: { hideOverlap: true },
          emphasis: { focus: "none" },
        };
      });
      addHumanBaselines(option, source);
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
