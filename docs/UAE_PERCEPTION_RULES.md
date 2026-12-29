# Heliora UAE Sign & Road Perception + Rule Engine

## Verified UAE Legal & Regulatory Sources (Dec 2026)

1. **Abu Dhabi 20 km/h Speed Buffer Removed (12 Aug 2018)**
   - Posted speed limit equals the radar enforcement threshold across Abu Dhabi Emirate.
   - Sources: [Arabian Business](https://www.arabianbusiness.com/abnews/402735-removal-of-speed-buffer-in-abu-dhabi-takes-effect), [Gulf News](https://gulfnews.com/uae/transport/20km-buffer-in-abu-dhabi-scrapped-1.2264755), [The National](https://www.thenationalnews.com/uae/covered-signs-create-confusion-over-removal-of-speed-buffer-in-abu-dhabi-1.759051).

2. **Abu Dhabi Fog Speed Limit (80 km/h Smart Gantries)**
   - During dense fog alerts, Abu Dhabi Police automatically reduce speed limits on major highways to **80 km/h** via smart overhead LED gantries (VMS).
   - Sources: [Gulf News (Oct 2026)](https://gulfnews.com/uae/dense-fog-hits-abu-dhabi-police-cut-speed-to-80kmh-on-major-roads-1.500699707), [The National (Oct 2026)](https://www.thenationalnews.com/news/uae/2026/10/07/fog-alert-issued-as-abu-dhabi-cuts-speed-limits-to-80kph-on-key-routes/).

3. **Abu Dhabi E311 Speed Limit Cut to 100 km/h (14 Sep 2026)**
   - Abu Dhabi Mobility reduced Sheikh Mohammed bin Rashid Al Maktoum Road (E311) from 120 km/h to **100 km/h** in both directions between Sheikh Zayed bin Sultan St and Al Khaleej Al Arabi St effective **14 September 2026**.
   - Sources: [Gulf News (11 Sep 2026)](https://gulfnews.com/uae/transport/abu-dhabi-cuts-speed-limit-on-e311-to-100-kmh-from-monday-1.500670767), [Khaleej Times](https://www.khaleejtimes.com/uae/transport/abu-dhabi-speed-limit-100kmph-e311-from-sept-14-2026), [The National](https://www.thenationalnews.com/news/uae/2026/09/11/abu-dhabi-speed-limit-e311-reduced/).

4. **UAE Federal Overtaking & Keep-Right Rules (1 Jan 2027)**
   - Cabinet Decision No. 174 of 2026 / UAE Ministry of Interior traffic regulations effective **1 January 2027**: strict keep-right lane discipline, six prohibited overtaking locations, and prohibition of right-side overtaking except in congested queues or when the lead vehicle is turning left.
   - Sources: [UAE Ministry of Interior](https://moi.gov.ae/en/media-center/news/110926n01), [Gulf News](https://gulfnews.com/living-in-uae/transport/uae-new-traffic-rules-overtaking-allowed-prohibited-1.500731264).

5. **Dubai Speed Buffer Removal & 30 km/h School Zones (1 Mar 2027)**
   - Effective **1 March 2027**, Dubai removes the 20 km/h radar speed buffer (alongside revised speed limits on 20 major roads) and enforces **30 km/h** speed limits in school zones.
   - Sources: [Arabian Business](https://www.arabianbusiness.com/business/transport/dubai-speed-limits-full-list-of-20-roads-with-new-speed-limits-from-march-1-2027), [Khaleej Times](https://www.khaleejtimes.com/uae/dubai-new-speed-limits-school-zones-delivery-bikes-buses-heavy-vehicles), [Al Kabban](https://alkabban.com/news/dubai-speed-buffer-removed-march-2027-new-speed-limits-20-roads/).

6. **Roundabout Priority — Traffic from the Left (Federal Decree-Law No. 14 of 2024, Art. 6)**
   - At roundabouts without signals or police control, vehicles already circulating / approaching from the **left** have right of way.
   - Sources: [Federal Decree-Law No. 14 of 2024 on Traffic Regulation, Art. 6](https://app.reallaw.ai/en/legal-table/doc/federal-decree-law-no-14-of-2024-on-traffic-regulation-914), [Gulf News](https://gulfnews.com/living-in-uae/transport/new-uae-traffic-law-when-should-you-give-way-and-when-do-you-have-the-right-of-way-1.1730289189795), [LEXAI / RTA Handbook](https://lexaidxb.com/en/blog/roundabout-rules-uae).

## Opt-In Safety Controls (Params)

All behaviour-changing controls that affect vehicle speed default to **OFF** (`0`):

| Param Key | Default | Role |
| --- | --- | --- |
| `HelioraUAE` | `1` | Passive speed-limit display & advisories |
| `HelioraUAECameraSigns` | `1` | Passive camera sign recognition & CAN/camera fusion display |
| `HelioraUAESignDetector` | `0` | **Opt-in**: run the UAE ONNX sign detector on the road camera (default OFF) |
| `HelioraUAESpeedLimitControl` | `0` | **Opt-in**: cap cruise target at fused speed limit + offset |
| `HelioraUAEFogSpeedControl` | `0` | **Opt-in**: cap cruise at 80 km/h when fog VMS gantry is detected |
| `HelioraUAESchoolZoneControl` | `0` | **Opt-in**: cap cruise in active Mon–Fri UAE school zones (30 km/h Dubai from 1 Mar 2027) |
| `HelioraUAERoundaboutYield` | `0` | **Opt-in**: slow on approach to a mapped roundabout & yield to traffic from the left (Art. 6). Yielding needs `HelioraObjectDetector`. Off: message only |
| `HelioraUAECurveSlowdown` | `0` | **Opt-in**: conservative curve slowdown tuning |
