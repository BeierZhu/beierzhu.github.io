function buildOption(data) {
  return {
    title: [
      { text: "SimpleVQA · 五个模型", subtext: "Correct / F-score (%) ↑" },
      { text: "" }
    ],
    xAxis: {
      type: "category",
      data: data.map(function (row) { return row.model; }),
      axisLabel: {
        formatter: function (name) { return name.replace(/-(?=[^-]*$)/, "\n"); }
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
        var items = Array.isArray(params) ? params : [params];
        if (!items.length || !items[0]) return "";
        return items[0].name + "<br>" + items.map(function (item) {
          return item.seriesName + ": " + Number(item.value).toFixed(2);
        }).join("<br>");
      }
    },
    legend: { show: true, data: ["Correct", "F-score"] },
    series: [
      {
        name: "Correct",
        type: "bar",
        barWidth: "26%",
        data: data.map(function (row) { return row.correct; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: {
          show: true,
          position: "insideTop",
          formatter: function (params) { return Number(params.value).toFixed(2); }
        }
      },
      {
        name: "F-score",
        type: "bar",
        barWidth: "26%",
        barGap: "30%",
        data: data.map(function (row) { return row.fscore; }),
        itemStyle: { color: "#F6B26B", borderRadius: [3, 3, 0, 0] },
        label: {
          show: true,
          position: "top",
          formatter: function (params) { return Number(params.value).toFixed(2); }
        }
      }
    ]
  };
}
