function buildOption(data) {
  function formatScore(value) {
    return String(Number(value)) + " 分";
  }

  return {
    title: [
      { text: "LiveBench · Qwen 系列 7B–9B", subtext: "Overall Score（满分 100 分）↑" },
      { text: "Qwen3-8B 与 Qwen3.5-9B 使用 Non-thinking 模式" }
    ],
    xAxis: {
      type: "category",
      data: data.map(function (row) { return row.model; }),
      axisLabel: {
        formatter: function (name) {
          return name.replace(/^Qwen-?/, "Qwen\n").replace("(Non-thinking)", "\n(Non-thinking)");
        }
      }
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLabel: { formatter: formatScore }
    },
    tooltip: {
      trigger: "axis",
      formatter: function (params) {
        if (!params) return "";
        var item = Array.isArray(params) ? params[0] : params;
        if (!item || item.value == null) return "";
        return item.name + "<br>Overall Score: " + formatScore(item.value);
      }
    },
    series: [
      {
        name: "Overall Score",
        type: "bar",
        data: data.map(function (row) { return row.score; }),
        itemStyle: { color: "#61A9BD" },
        label: { show: true, position: "top", formatter: function (params) { return formatScore(params.value); } }
      }
    ]
  };
}
