function buildOption(data) {
  function formatScore(value) {
    return Number(value).toFixed(2) + "%";
  }

  return {
    title: [
      { text: "AIME · Qwen 系列 7B–9B", subtext: "AVG@64（%）↑" },
      { text: "AIME 2024 与 AIME 2025 分别展示，不合并平均；单位：%" }
    ],
    legend: { data: ["AIME 2024", "AIME 2025"] },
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
    series: [2024, 2025].map(function (year, index) {
      return {
        name: "AIME " + year,
        type: "bar",
        data: data.filter(function (row) { return row.year === year; }).map(function (row) { return row.score; }),
        itemStyle: { color: ["#61A9BD", "#CED14E"][index] },
        label: { show: true, position: "top", formatter: function (params) { return formatScore(params.value); } }
      };
    })
  };
}
