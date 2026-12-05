"""Exercise the extracted file:// exhibit with networking disabled in a real Chromium browser."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from playwright.sync_api import sync_playwright


def check(results, browser_channel, evidence):
    results = results.resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    errors, remote_requests = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=browser_channel, headless=True, args=["--disable-gpu"])
        session = browser.new_context(offline=True, viewport={"width": 1400, "height": 950}, device_scale_factor=1)
        page = session.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: remote_requests.append(request.url) if urlsplit(request.url).scheme in {"http","https"} else None)
        page.goto((results/"index.html").as_uri(), wait_until="load")
        page.wait_for_selector("#image-grid svg")
        preview = page.evaluate("window.RESTOREGROUND.preview")
        records = page.evaluate("window.RESTOREGROUND.records.length")
        cases = page.evaluate("window.RESTOREGROUND.cases.length")
        if not preview:
            assert records == 5700 and 0 < cases <= 12
        assert page.get_by_role("heading",name="图像复原与视觉定位").is_visible()
        sample = page.locator("#expression").inner_text()
        initial_case = int(page.locator("#case-select").input_value())
        assert sample
        page.screenshot(path=evidence/"offline-desktop.png")

        page.locator("#degradation").select_option("gaussian")
        assert page.locator("#image-grid svg").count() == 3
        assert page.locator("#image-grid svg rect").count() >= 3
        page.locator("#gt-toggle").uncheck()
        assert page.locator('#image-grid svg rect:not([stroke-dasharray])').count() == 0
        page.locator("#gt-toggle").check()
        page.locator("#pred-toggle").uncheck()
        assert page.locator("#image-grid svg rect[stroke-dasharray]").count() == 0
        page.locator("#pred-toggle").check()
        page.locator("#policy").select_option("fence")
        if page.locator("#policy option[value=pixels]").count():
            page.locator("#policy").select_option("pixels")
            assert "处理画布" in page.locator("#case-raw").inner_text()
            page.locator("#policy").select_option("fence")
        for shape in page.locator("#image-grid svg").all():
            assert shape.get_attribute("viewBox")
        first = page.evaluate("""() => {
          const d=window.RESTOREGROUND, s=d.samples[document.querySelector('#photo-expression').value];
          const rect=document.querySelector('#image-grid svg rect:not([stroke-dasharray])');
          return [s.gt, s.width, s.height, ['x','y','width','height'].map(k=>Number(rect.getAttribute(k)))];
        }""")
        gt,w,h,coords=first
        assert all(abs(a-b)<1e-6 for a,b in zip(coords,(gt[0]*w/1000,gt[1]*h/1000,(gt[2]-gt[0])*w/1000,(gt[3]-gt[1])*h/1000)))
        page.get_by_role("button",name="看模型输入").click()
        assert page.locator("#image-grid svg image").first.get_attribute("href").endswith("/clean.png")
        page.get_by_role("button",name="看原始照片").click()
        assert page.locator("#image-grid svg image").first.get_attribute("href").endswith("/original.jpg")
        page.get_by_role("button",name="放大").first.click()
        assert page.locator("dialog[open] svg").is_visible()
        page.get_by_role("button",name="关闭").click()
        page.locator("#degradation").select_option("motion")
        assert page.locator("#image-grid svg").count() == 2
        page.locator("#degradation").select_option("downsample")
        assert page.locator("#image-grid svg").count() == 3
        if not preview:
            page.locator("#arm").select_option("clean")
            assert "此组合未评测" in page.locator("#image-grid article").last.inner_text()
        if cases > 1:
            page.locator("#next-case").click()
            assert int(page.locator("#case-select").input_value()) == (initial_case+1) % cases
            page.locator("#prev-case").click()
            assert page.locator("#expression").inner_text() == sample

        page.get_by_role("link",name="全部预测").click()
        first_record = page.evaluate("window.RESTOREGROUND.records[0]")
        page.locator("#filter-arm").select_option(first_record["arm"])
        page.locator("#filter-view").select_option(first_record["v"])
        page.locator("#search").fill(first_record["id"])
        page.locator("#pred-body button").filter(has_text=first_record["id"]).first.click()
        assert page.locator("#prediction-raw pre").text_content() == first_record["raw"]
        linked = page.evaluate("""() => {
          const d = window.RESTOREGROUND, ids = new Set(d.cases.map(c => c.id));
          const photos = new Set(d.cases.map(c => d.samples[c.id].image));
          const eligible = Object.keys(d.samples).filter(id => photos.has(d.samples[id].image));
          const example = d.records.find(r => !ids.has(r.id) && photos.has(d.samples[r.id].image));
          return {expressions: eligible.length, example};
        }""")
        if linked.get("example"):
            other = linked["example"]
            page.locator("#filter-arm").select_option(other["arm"])
            page.locator("#filter-view").select_option(other["v"])
            page.locator("#search").fill(other["id"])
            page.get_by_role("button", name=other["id"], exact=True).first.click()
            page.get_by_role("button", name="在样本对照中查看").click()
            assert page.locator("#photo-expression").input_value() == other["id"]
            assert page.locator("#case-raw pre").text_content() == other["raw"]
            alternate = page.locator("#photo-expression option").evaluate_all(
                "options => options.find(o => !o.selected).value")
            page.locator("#photo-expression").select_option(alternate)
            assert alternate in page.locator("#case-meta").inner_text()
            page.get_by_role("link",name="全部预测").click()
        page.locator("#search").fill("no-match-restoreground")
        assert "没有匹配" in page.locator("#pred-body").inner_text()
        page.locator("#search").fill("")
        page.locator("#filter-arm").select_option("")
        page.locator("#filter-view").select_option("")
        if records > 25:
            page.locator("#next-page").click()
            assert "第 2 /" in page.locator("#page-count").inner_text()
        page.get_by_role("link",name="实验指标",exact=True).click()
        if not preview:
            assert page.locator("#metric-content table").first.locator("tbody tr").count() == 9
            page.screenshot(path=evidence/"offline-metrics.png")
        page.get_by_role("link",name="训练记录",exact=True).click()
        if not preview:
            assert page.locator("#training-content table tbody tr").count() == 2
        all_assets = page.evaluate("""() => {
          const names = new Set();
          for (const p of Object.values(window.RESTOREGROUND.photos)) {
            names.add(p.original);
            for (const v of Object.values(p.views)) names.add(v.path);
          }
          for (const im of document.querySelectorAll('img')) names.add(im.getAttribute('src'));
          return [...names];
        }""")
        for path in all_assets:
            ok = page.evaluate("""async (path) => {
              const img = new Image(); img.src = path;
              try { await img.decode(); return img.naturalWidth > 0 && img.naturalHeight > 0; } catch { return false; }
            }""", path)
            assert ok, path
        if not preview:
            links = page.locator("a[href]").evaluate_all("nodes => nodes.map(n=>n.getAttribute('href'))")
            for url in links:
                if url.startswith("#"): continue
                assert not urlsplit(url).scheme and (results/unquote(url)).is_file(), url
            page.get_by_role("link",name="实验报告").click()
            assert page.get_by_role("heading",name="RestoreGround-VLM 实验报告",exact=True).is_visible()
            assert page.locator(".report-page table").count() >= 6
            for tag,url in page.locator(".report-page a, .report-page img").evaluate_all(
                    "nodes => nodes.map(n => [n.tagName, n.getAttribute('href') || n.getAttribute('src')])"):
                if tag=="A" and urlsplit(url).scheme=="https":
                    continue
                assert not urlsplit(url).scheme and (results/unquote(url)).is_file(), url
            page.get_by_role("link",name="返回离线展示").click()
        page.get_by_role("link",name="样本对照").click()
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=evidence/"offline-phone.png")
        assert errors == [], errors
        assert remote_requests == [], remote_requests
        browser.close()
    record = dict(network_disabled=True, cloud_requests=remote_requests, javascript_errors=errors,
                  split="val" if preview else "test", predictions=records, representative_photos=cases,
                  expressions_with_photos=linked["expressions"],
                  local_images_decoded=len(all_assets), tested_widths=[1400,390], browser_channel=browser_channel)
    (evidence/"offline-check.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(record))
    return record


def check_archive(archive, browser_channel, evidence):
    from result_bundle import INDEX, archive_checksum, read_index, unpack
    digest=archive_checksum(archive)
    if read_index(archive)["stage"]!="complete-results":
        raise ValueError("Choose the complete exhibition ZIP")
    with TemporaryDirectory(prefix="restoreground-offline-") as scratch:
        root=Path(scratch)
        manifest=unpack(archive,root)
        with ZipFile(archive) as source:
            (root/INDEX).write_bytes(source.read(INDEX))
        tested=check(root,browser_channel,evidence)
    proof=dict(archive=archive.name,sha256=digest,verified_files=len(manifest["files"]),
               extracted_in_empty_directory=True,offline_browser=tested)
    (evidence/"portable-check.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf-8")
    print(f"Verified the portable ZIP in a fresh directory: {digest}")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("Results"),help="An extracted Results folder or the complete ZIP")
    p.add_argument("--browser-channel",default="msedge",help="Installed Chromium browser, e.g. msedge or chrome")
    p.add_argument("--evidence",type=Path,default=Path("runs/offline-check"))
    args=p.parse_args()
    (check_archive if args.results.is_file() else check)(args.results,args.browser_channel,args.evidence)
