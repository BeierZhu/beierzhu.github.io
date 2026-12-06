function buildOption(data) {
  function formatScore(value) {
    return Number(value).toFixed(2);
  }

  return {
    title: [
      { text: "WritingBench · Qwen 系列 7B–9B", subtext: "Judge Score (max 100) ↑ · Judge: Critic Model" },
      { text: "" }
    ],
    xAxis: {
      type: "category",
      data: data.map(function (row) { return row.model; }),
      axisLabel: {
        formatter: function (name) { return name.replace(/^Qwen-?/, "Qwen\n"); }
      }
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLabel: { formatter: function (value) { return String(Number(value)); } }
    },
    tooltip: {
      trigger: "axis",
      formatter: function (params) {
        if (!params) return "";
        var item = Array.isArray(params) ? params[0] : params;
        if (!item || item.value == null) return "";
        return item.name + "<br>Judge Score: " + formatScore(item.value) + "<br>Judge: Critic Model";
      }
    },
    series: [
      {
        name: "Judge Score",
        type: "bar",
        barWidth: "28%",
        data: data.map(function (row) { return row.score; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: { show: true, position: "top", formatter: function (params) { return String(Math.round(Number(params.value))); } }
      }
    ]
  };
}
