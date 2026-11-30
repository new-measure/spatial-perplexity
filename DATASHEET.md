# Datasheet: Spatial Perplexity

## Contents

`data/places.jsonl` holds 1,000 places, one JSON object per line:

| Field | Meaning |
|---|---|
| `id` | Stable task id, `<state>-<nn>`, e.g. `AK-01` |
| `google_place_id` | Google Place ID |
| `name` | Place name as listed by Google |
| `address` | Google formatted street address |
| `city` | The metro the place belongs to (the state's largest city) |
| `state`, `state_code` | US state |
| `latitude`, `longitude` | **Reference answer** (WGS84, Google's coordinates for the place) |

There are 50 states × 20 places. Rows are ordered by state.

## How the places were chosen

1. **City.** For each state, the largest city by population in the US Census Bureau's Vintage 2025 estimates:

   AK Anchorage, AL Huntsville, AR Little Rock, AZ Phoenix, CA Los Angeles, CO Denver, CT Bridgeport,
   DE Wilmington, FL Jacksonville, GA Atlanta, HI Honolulu, IA Des Moines, ID Boise, IL Chicago, IN Indianapolis,
   KS Wichita, KY Louisville, LA New Orleans, MA Boston, MD Baltimore, ME Portland, MI Detroit, MN Minneapolis,
   MO Kansas City, MS Jackson, MT Billings, NC Charlotte, ND Fargo, NE Omaha, NH Manchester, NJ Newark,
   NM Albuquerque, NV Las Vegas, NY New York City, OH Columbus, OK Oklahoma City, OR Portland, PA Philadelphia,
   RI Providence, SC Charleston, SD Sioux Falls, TN Nashville, TX Houston, UT Salt Lake City, VA Virginia Beach,
   VT Burlington, WA Seattle, WI Milwaukee, WV Charleston, WY Cheyenne.

   Honolulu is the Urban Honolulu CDP. Indianapolis, Louisville and Nashville are their consolidated city-county
   governments.

2. **Area.** Within 20 km of a fixed downtown centre, and in the same state according to Google. There is no
   municipal-boundary check, so a place can be in a neighbouring town. This 20 km sampling radius is not disclosed to the
   model in the prompt.

3. **Discovery.** Google Places Nearby Search, ranked by popularity, across eight groups of place types: attractions,
   parks, venues, civic and education, hospitals and transport, shopping, places of worship, and hotels. Searches ran
   at the downtown centre and at six points 10 km out, so places spread across the whole area rather than clustering
   downtown.

4. **Quality filters.** A place is kept only if:
   - its address starts with a **street number** (not a block range such as `301-399 Main St`);
   - it has **at least 200 Google reviews**;
   - its name is not just the city or state ("Montpelier", "City of X");
   - its name is not a bare category ("Park", "Sports field with stadium");
   - it is not a sub-unit of a larger place (parking, box office, emergency room, medical records, entrance and similar);
   - it is not an area or road.

5. **Duplicates.** Two places with the same normalised street address, or less than 150 m apart, count as one place;
   at most one of them is used.

6. **Count.** 20 places per city, 1,000 in total, each a distinct Google Place ID.

## Collection

Collected from the Google Places API (New) in November 2026. Names, addresses and coordinates are as Google reported them
at that time and are not refreshed.

## Known limitations

- **US only**, and only each state's largest city. Results say nothing about rural areas or other countries.
- **Popular places only** (200+ reviews). Obscure places are likely harder.
- **Reference point.** Google's coordinate for a large site (a stadium, park, mall, campus, or airport) is one point in
  an area that may be hundreds of metres across. A sensible answer at a different part of the site can miss a tight
  threshold.
- **Change over time.** Businesses open, close and move. A model trained on older data may place a business where it
  used to be.
- **Contamination.** Once published, the places and coordinates may appear in future training data.
