function buildOption(data) {
  function formatScore(value) {
    var score = Number(value);
    return score.toFixed(2) + "%";
  }

  return {
    title: [
      { text: "IFEval · Qwen 系列 7B–9B", subtext: "Prompt-level Strict Accuracy (%) ↑" },
      { text: "", show: false }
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
        return item.name + "<br>Prompt-level Strict Accuracy: " + formatScore(item.value);
      }
    },
    series: [
      {
        name: "Prompt-level Strict Accuracy",
        type: "bar",
        data: data.map(function (row) { return row.score; }),
        itemStyle: { color: "#61A9BD" },
        label: { show: true, position: "top", formatter: function (params) { return formatScore(params.value); } }
      }
    ]
  };
}
