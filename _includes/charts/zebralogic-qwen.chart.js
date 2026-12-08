function buildOption(data) {
  function formatAccuracy(value) {
    return String(Number(value));
  }

  function modelName(row) {
    return row.model.replace(/\((?:Non-thinking|Thinking)\)$/, "");
  }

  var models = data.filter(function (row) {
    return row.model.indexOf("(Thinking)") === -1;
  }).map(modelName);

  return {
    title: [
      { text: "ZebraLogic · Qwen 系列 7B–9B", subtext: "Puzzle-level Accuracy (%) ↑" },
      { text: "" }
    ],
    legend: { data: ["Non-thinking", "Thinking"] },
    xAxis: {
      type: "category",
      data: models,
      axisLabel: {
        formatter: function (name) {
          return name.replace(/^Qwen-?/, "Qwen\n");
        }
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
        var items = (Array.isArray(params) ? params : [params]).filter(function (item) {
          return item && item.value != null && item.value !== "-";
        });
        if (!items.length) return "";
        return items[0].name + "<br>" + items.map(function (item) {
          var label = item.seriesName === "Thinking" ? "Thinking" :
            (/^Qwen3(?:\.5)?-/.test(item.name) ? "Non-thinking" : "Puzzle-level Accuracy");
          return label + ": " + formatAccuracy(item.value);
        }).join("<br>");
      }
    },
    series: [
      {
        name: "Non-thinking",
        type: "bar",
        barWidth: "28%",
        z: 3,
        data: data.filter(function (row) { return row.model.indexOf("(Thinking)") === -1; }).map(function (row) { return row.accuracy; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: { show: true, position: "top", formatter: function (params) { return String(Math.round(Number(params.value))); } }
      },
      {
        name: "Thinking",
        type: "bar",
        barWidth: "28%",
        barGap: "-100%",
        z: 2,
        data: models.map(function (model) {
          var row = data.find(function (item) { return modelName(item) === model && item.model.indexOf("(Thinking)") !== -1; });
          return row ? row.accuracy : null;
        }),
        itemStyle: { color: "#FFD2B4", borderRadius: [3, 3, 0, 0] },
        label: { show: true, position: "top", formatter: function (params) { return String(Math.round(Number(params.value))); } }
      }
    ]
  };
}
