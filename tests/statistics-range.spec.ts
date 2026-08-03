import { expect, test } from "@playwright/test";
import { buildStatisticsRange } from "../src/components/settings/statistics/statisticsRange";

test.describe("statistics ranges", () => {
  test("uses local calendar boundaries and a half-open current end", () => {
    const now = new Date(2026, 6, 15, 14, 30, 20, 123).getTime();

    expect(buildStatisticsRange("today", now)).toEqual({
      start_ms: new Date(2026, 6, 15).getTime(),
      end_ms: now + 1,
    });
    expect(buildStatisticsRange("sevenDays", now)).toEqual({
      start_ms: new Date(2026, 6, 9).getTime(),
      end_ms: now + 1,
    });
    expect(buildStatisticsRange("thirtyDays", now)).toEqual({
      start_ms: new Date(2026, 5, 16).getTime(),
      end_ms: now + 1,
    });
  });

  test("starts all-time ranges at the Unix epoch", () => {
    const now = Date.now();

    expect(buildStatisticsRange("allTime", now)).toEqual({
      start_ms: 0,
      end_ms: now + 1,
    });
  });
});
