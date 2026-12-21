function buildOption(data) {
  return {
    title: [
      { text: "MMBench · 五个模型", subtext: "CircularEval Accuracy (%) ↑" },
      { text: "" }
    ],
    legend: {
      show: true,
      data: ["英文版 CircularEval Accuracy", "中文版 CircularEval Accuracy"]
    },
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
        if (!params || !params.length) return "";
        return params[0].name + params.map(function (item) {
          return "<br>" + item.seriesName + ": " + Number(item.value).toFixed(2);
        }).join("");
      }
    },
    series: [
      {
        name: "英文版 CircularEval Accuracy",
        type: "bar",
        data: data.map(function (row) { return row.englishVersion; }),
        itemStyle: { color: "#FFCBA4", borderRadius: [3, 3, 0, 0] },
        label: {
          show: true,
          position: "top",
          formatter: function (params) { return Number(params.value).toFixed(2); }
        }
      },
      {
        name: "中文版 CircularEval Accuracy",
        type: "bar",
        data: data.map(function (row) { return row.chineseVersion; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: {
          show: true,
          position: "top",
          formatter: function (params) { return Number(params.value).toFixed(2); }
        }
      }
    ]
  };
}
