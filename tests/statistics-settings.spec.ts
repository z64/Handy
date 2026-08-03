import { expect, test } from "@playwright/test";

test.describe("statistics settings", () => {
  test("renders backend metrics", async ({ page }) => {
    await page.goto("/tests/fixtures/statistics.html");

    await expect(page.getByText("42", { exact: true })).toBeVisible();
    await expect(page.getByText("1,234", { exact: true })).toBeVisible();
    await expect(page.getByText("1 hr 0 min", { exact: true })).toBeVisible();
    const wpmCard = page
      .getByRole("heading", {
        name: "Approximate speaking rate",
      })
      .locator("..")
      .locator("..");
    await expect(wpmCard).toContainText("20.6");
    await expect(wpmCard).toContainText("WPM");
    await expect(page.getByText("Transcription latency")).toBeVisible();
    await expect(page.getByText("Post-processing latency")).toBeVisible();
    await expect(page.getByText("Based on 42 samples")).toBeVisible();
    await expect(page.getByText("Based on 12 samples")).toBeVisible();
  });

  test("renders empty and query-error states", async ({ page }) => {
    await page.goto("/tests/fixtures/statistics.html?scenario=empty");
    await expect(page.getByText("No data in this range")).toBeVisible();
    await expect(page.getByText("0 WPM", { exact: true })).toHaveCount(0);

    await page.goto("/tests/fixtures/statistics.html?scenario=error");
    await expect(page.getByRole("alert")).toContainText(
      "Statistics could not be loaded",
    );
    await page.getByRole("button", { name: "Try again" }).click();
    await expect
      .poll(() =>
        page.evaluate(
          () =>
            window.statisticsFixture.calls.filter(
              ({ command }) => command === "get_statistics_summary",
            ).length,
        ),
      )
      .toBe(2);
  });

  test("shows no measurement instead of zero for unavailable WPM", async ({
    page,
  }) => {
    await page.goto("/tests/fixtures/statistics.html?scenario=no-wpm");
    const wpmCard = page
      .getByRole("heading", {
        name: "Approximate speaking rate",
      })
      .locator("..")
      .locator("..");
    await expect(wpmCard).toContainText("No measurement available");
    await expect(wpmCard).not.toContainText("WPM");
  });

  test("explains unavailable post-processing samples", async ({ page }) => {
    await page.goto(
      "/tests/fixtures/statistics.html?scenario=no-post-processing",
    );
    await expect(
      page.getByText(
        "No completed post-processed samples exist in the selected range.",
      ),
    ).toBeVisible();
  });

  test("reloads for range changes and update events", async ({ page }) => {
    await page.goto("/tests/fixtures/statistics.html");
    await expect(page.getByText("42", { exact: true })).toBeVisible();

    await page.getByRole("button", { name: "Today" }).click();
    await expect
      .poll(() =>
        page.evaluate(() => {
          const calls = window.statisticsFixture.calls.filter(
            ({ command }) => command === "get_statistics_summary",
          );
          return calls.length;
        }),
      )
      .toBe(2);

    const range = await page.evaluate(() => {
      const calls = window.statisticsFixture.calls.filter(
        ({ command }) => command === "get_statistics_summary",
      );
      return (calls[calls.length - 1]?.payload as { range: unknown }).range;
    });
    const requestedRange = range as { start_ms: number; end_ms: number };
    const requestTime = new Date(requestedRange.end_ms - 1);
    requestTime.setHours(0, 0, 0, 0);
    expect(requestedRange.start_ms).toBe(requestTime.getTime());
    expect(requestedRange.end_ms).toBeGreaterThan(requestedRange.start_ms);

    await page.evaluate(async () => {
      window.statisticsFixture.setCount(7);
      await window.statisticsFixture.emitUpdate();
    });
    await expect(page.getByText("7", { exact: true })).toBeVisible();
  });

  test("does not let an older range response replace a newer one", async ({
    page,
  }) => {
    await page.goto("/tests/fixtures/statistics.html?scenario=stale");
    await expect
      .poll(() =>
        page.evaluate(
          () =>
            window.statisticsFixture.calls.filter(
              ({ command }) => command === "get_statistics_summary",
            ).length,
        ),
      )
      .toBe(1);

    await page.getByRole("button", { name: "Today" }).click();
    await expect(page.getByText("7", { exact: true })).toBeVisible();
    await page.waitForTimeout(200);
    await expect(page.getByText("7", { exact: true })).toBeVisible();
    await expect(page.getByText("99", { exact: true })).toHaveCount(0);
  });

  test("reset affects statistics only and refreshes the empty state", async ({
    page,
  }) => {
    await page.goto("/tests/fixtures/statistics.html");
    await expect(page.getByText("42", { exact: true })).toBeVisible();

    await page
      .getByRole("button", { name: "Open clear statistics confirmation" })
      .click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toContainText("History entries and recordings");
    await dialog.getByRole("button", { name: "Clear statistics" }).click();

    await expect(page.getByText("No data in this range")).toBeVisible();
    const commands = await page.evaluate(() =>
      window.statisticsFixture.calls.map(({ command }) => command),
    );
    expect(commands).toContain("reset_statistics");
    expect(commands.some((command) => command.includes("history"))).toBe(false);
  });

  test("keeps reset confirmation open when reset fails", async ({ page }) => {
    await page.goto("/tests/fixtures/statistics.html?scenario=reset-error");
    await page
      .getByRole("button", { name: "Open clear statistics confirmation" })
      .click();
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("button", { name: "Clear statistics" }).click();

    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole("alert")).toContainText(
      "Statistics could not be loaded",
    );
  });
});
