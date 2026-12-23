"""Flood map in Google Earth Engine (Phase 2b): S1 GRD, speckle filter, Otsu, JRC mask.

``ee`` is passed in, so tests can use a mock and no credentials are needed to import this.
Everything here builds a server-side graph; nothing is computed until getInfo or an export.
"""

from __future__ import annotations

from typing import Any

S1 = "COPERNICUS/S1_GRD"
JRC = "JRC/GSW1_4/GlobalSurfaceWater"
SCALE = 10


def s1_mosaic(ee: Any, aoi: Any, dates: tuple[str, str], orbit: int | None = None) -> Any:
    """Median VV/VH (already dB in GRD) over the window. End date is exclusive in filterDate."""
    col = (
        ee.ImageCollection(S1)
        .filterBounds(aoi)
        .filterDate(dates[0], ee.Date(dates[1]).advance(1, "day"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"])
    )
    if orbit is not None:
        col = col.filter(ee.Filter.eq("relativeOrbitNumber_start", orbit))
    return col.median().clip(aoi)


def scene_list(ee: Any, aoi: Any, dates: tuple[str, str]) -> Any:
    """Server-side list of {date, orbit, direction} for the scenes the mosaic is built from."""
    col = (
        ee.ImageCollection(S1)
        .filterBounds(aoi)
        .filterDate(dates[0], ee.Date(dates[1]).advance(1, "day"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    return col.toList(500).map(
        lambda i: ee.Dictionary(
            {
                "id": ee.Image(i).id(),
                "orbit": ee.Image(i).get("relativeOrbitNumber_start"),
                "direction": ee.Image(i).get("orbitProperties_pass"),
            }
        )
    )


def observed_pct(ee: Any, before: Any, during: Any, districts: Any, scale: int = 100) -> Any:
    """Percent of each district with a valid VV pixel in BOTH mosaics (``mask()`` is 0 where
    the median had no scene)."""
    both = before.select("VV").mask().And(during.select("VV").mask()).rename("observed")
    return both.multiply(100).reduceRegions(
        collection=districts, reducer=ee.Reducer.mean(), scale=scale, tileScale=4
    )


def status_for(observed: float, min_observed_pct: float) -> str:
    """Coverage rule: below the cutoff a district is 'partially observed', never 'low flooding'."""
    return "ok" if observed >= min_observed_pct else "partially_observed"


def speckle(ee: Any, image: Any, radius_m: int = 30) -> Any:
    """Focal median. A simpler filter than the local pipeline's Lee (recorded as a difference)."""
    return image.focal_median(radius_m, "circle", "meters")


def otsu_from_histogram(ee: Any, histogram: Any) -> Any:
    """Server-side Otsu over an ``ee.Reducer.histogram`` result (counts + bucketMeans)."""
    counts = ee.Array(ee.Dictionary(histogram).get("histogram"))
    means = ee.Array(ee.Dictionary(histogram).get("bucketMeans"))
    size = means.length().get([0])
    total = counts.reduce(ee.Reducer.sum(), [0]).get([0])
    total_sum = means.multiply(counts).reduce(ee.Reducer.sum(), [0]).get([0])
    mean = total_sum.divide(total)

    def between(i: Any) -> Any:
        a_counts = counts.slice(0, 0, i)
        a_count = a_counts.reduce(ee.Reducer.sum(), [0]).get([0])
        a_mean = (
            means.slice(0, 0, i).multiply(a_counts).reduce(ee.Reducer.sum(), [0])
            .get([0]).divide(a_count)
        )  # fmt: skip
        b_count = total.subtract(a_count)
        b_mean = total_sum.subtract(a_count.multiply(a_mean)).divide(b_count)
        return a_count.multiply(a_mean.subtract(mean).pow(2)).add(
            b_count.multiply(b_mean.subtract(mean).pow(2))
        )

    scores = ee.List.sequence(1, size.subtract(1)).map(between)
    return means.sort(ee.Array(scores.add(0))).get([-1])


def permanent_water(ee: Any, occurrence_pct: int = 80) -> Any:
    return ee.Image(JRC).select("occurrence").gte(occurrence_pct).unmask(0)


def flood_image(ee: Any, before: Any, during: Any, threshold_db: Any, permanent: Any) -> Any:
    """1 where water during the flood, not before, and not permanent."""
    water = during.select("VV").lt(threshold_db)
    was_water = before.select("VV").lt(threshold_db)
    return water.And(was_water.Not()).And(permanent.Not()).rename("flood").toByte()


def area_per_district(ee: Any, flood: Any, districts: Any, scale: int = SCALE) -> Any:
    """Server-side flooded hectares per district (``reduceRegions``)."""
    hectares = flood.multiply(ee.Image.pixelArea()).divide(10_000)
    return hectares.reduceRegions(
        collection=districts, reducer=ee.Reducer.sum(), scale=scale, tileScale=4
    )


def export_flood(ee: Any, flood: Any, aoi: Any, name: str, scale: int = SCALE) -> Any:
    task = ee.batch.Export.image.toDrive(
        image=flood, description=name, folder="agriflood", region=aoi, scale=scale,
        maxPixels=1e10,
    )  # fmt: skip
    task.start()
    return task
