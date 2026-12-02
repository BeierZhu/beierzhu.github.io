function buildOption(data) {
  function formatScore(value) {
    return Number(value).toFixed(2) + " 分";
  }

  return {
    title: [
      { text: "WritingBench · Qwen 系列 7B–9B", subtext: "Judge Score（满分 100 分）↑" },
      { text: "裁判：Critic Model；六个模型，满分 100 分" }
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
      axisLabel: { formatter: formatScore }
    },
    tooltip: {
      trigger: "axis",
      formatter: function (params) {
        if (!params) return "";
        var item = Array.isArray(params) ? params[0] : params;
        if (!item || item.value == null) return "";
        return item.name + "<br>Judge Score: " + formatScore(item.value) + " / 100<br>Judge: Critic Model";
      }
    },
    series: [
      {
        name: "Judge Score",
        type: "bar",
        data: data.map(function (row) { return row.score; }),
        itemStyle: { color: "#61A9BD" },
        label: { show: true, position: "top", formatter: function (params) { return formatScore(params.value); } }
      }
    ]
  };
}
