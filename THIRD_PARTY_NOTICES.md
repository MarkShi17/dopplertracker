# Third-party notices

## Published reference results from an earlier open-source implementation

Two real-recording studies in this repository start from event windows, coarse
candidate lists and baseline results published by an earlier open-source
implementation of the same method (commit a16b7006dfe38b4880919ca2652f402342686289).
No code from that implementation is included here. Files derived from its published
data:

- `docs/results/oyster-bay/coarse-shortlist.json`
- `docs/results/oyster-bay/published-baseline.json`
- `docs/results/oyster-bay/published-provenance.json`
- `docs/results/campaign/eagle-cam-heldout/` (start candidate and event times)

The download scripts `scripts/fetch_video_example.sh` and
`scripts/fetch_eagle_cam_example.sh` fetch the original files at that commit.
That data is provided under the following licence:

```
MIT License

Copyright (c) 2026 MacCallister Higgins

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Flight, weather and aircraft-type data

- ADS-B history: [adsb.lol historical archive](https://github.com/adsblol/globe_history_2024), ODbL.
- Weather profiles: [Open-Meteo](https://open-meteo.com/), CC BY 4.0.
- Aircraft type list: the OpenSky copy of ICAO Doc 8643.
