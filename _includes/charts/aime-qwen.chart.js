function buildOption(data) {
  function formatScore(value) {
    return Number(value).toFixed(2);
  }

  return {
    title: [
      { text: "AIME · Qwen 系列 7B–9B", subtext: "AVG@64（%）↑" },
      { text: "" }
    ],
    legend: { data: ["AIME 2025", "AIME 2024"] },
    xAxis: {
      type: "category",
      data: data.filter(function (row) { return row.year === 2024; }).map(function (row) { return row.model.split(" · ")[0]; }),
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
        var items = Array.isArray(params) ? params : [params];
        return items.filter(function (item) { return item && item.value != null; }).map(function (item) {
          return item.name + " · " + item.seriesName + "<br>AVG@64: " + formatScore(item.value);
        }).join("<br>");
      }
    },
    series: [2025, 2024].map(function (year, index) {
      return {
        name: "AIME " + year,
        type: "bar",
        barWidth: "28%",
        barGap: index === 1 ? "-100%" : undefined,
        z: index === 0 ? 3 : 2,
        data: data.filter(function (row) { return row.year === year; }).map(function (row) { return row.score; }),
        itemStyle: { color: ["#FF7018", "#FFD2B4"][index], borderRadius: [3, 3, 0, 0] },
        label: { show: true, position: "top", formatter: function (params) { return formatScore(params.value); } }
      };
    })
  };
}
