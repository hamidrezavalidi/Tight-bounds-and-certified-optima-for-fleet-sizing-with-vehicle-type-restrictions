# Data

`trips/` holds one weekday of bus trips for each of four cities, extracted from the public GTFS feeds of the transit
agencies. Each file is a gzipped CSV with one row per trip, sorted by departure:

| Column | Meaning |
|---|---|
| `start_seconds`, `end_seconds` | first departure and last arrival, in seconds after midnight of the service day (may exceed 24 h) |
| `origin_lat`, `origin_lon` | first stop of the trip |
| `destination_lat`, `destination_lon` | last stop of the trip |
| `route_id` | route of the trip, as in the feed |

| File | City | Agency | Source | Downloaded | Service day | Trips | Routes kept |
|---|---|---|---|---|---|---|---|
| `brisbane.csv.gz` | Brisbane (South East Queensland) | Translink, Department of Transport and Main Roads, Queensland Government | https://gtfsrt.api.translink.com.au/GTFS/SEQ_GTFS.zip (listed on data.qld.gov.au) | 2026-12-10 | 2027-01-19 | 21,115 | bus (route type 3) |
| `helsinki.csv.gz` | Helsinki region | Helsinki Region Transport (HSL) | https://infopalvelut.storage.hsldev.com/gtfs/hsl.zip (HSL open data) | 2026-12-12 | 2026-12-15 | 19,292 | bus (route types 701, 702, 704) |
| `melbourne.csv.gz` | Melbourne (metropolitan bus) | Department of Transport and Planning, Victoria | GTFS Schedule on opendata.transport.vic.gov.au; the metropolitan bus feed (folder 4 of the statewide gtfs.zip) | 2026-12-12 | 2026-12-15 | 23,665 | bus (route type 3) |
| `montreal.csv.gz` | Montreal | Societe de transport de Montreal (STM) | https://www.stm.info/sites/default/files/gtfs/gtfs_stm.zip (listed on Donnees Quebec) | 2026-12-12 | 2027-01-05 | 18,125 | bus (route type 3) |

The service day is the Tuesday with the most trips in each feed. `fleetsize.timetable.load_trips` reads a table;
`manifest.json` records the service day, the number of trips and checksums.

## How the tables were made

`extract_trips.py` reads a GTFS feed, picks the service day, keeps the trips of the bus routes, and writes first
departure, last arrival, first and last stop and route of every trip whose arrival is after its departure. Nothing
else from the feeds is used: vehicle movements between trips are derived from the stop coordinates (great-circle
distance at 25 km/h, plus a 3-minute layover). The agencies replace their feeds regularly; a fresh download covers a
different period and gives different tables. Checksums (SHA-256) of the feeds used and of the tables:

| City | Feed | Table |
|---|---|---|
| brisbane | `280efb8fc2606b794368e317a1de090a2345f0273376cb189b2f8b884d3695dd` | `18fc59b763e103c823c2154f0177b5408e0a149db2eac9bae0cc1ba192e15566` |
| helsinki | `e725e9436bfc63df5a8569547e3b11f1f9e74d56e30d052440d10a847cf14ac7` | `a735c02a0c67b9be0cf4275bcb3870a7eb8e2fe95e2ed1d4516401e8e0332817` |
| melbourne | `e08788ef3c6657b9bb92148cfa304497341e53d3401c092b8010789683f0b34b` | `b4ae09f2535bce0fcabb356002f0e98d9d3360b793b8adc1308a2690df175668` |
| montreal | `d2a0c3de7763c4635e4b8f551fcb29871af411697019a403743f1412a4cc8ed4` | `18d7fcafe307aa00d054f732567f8dbbec191d03e57483055fe66ae3e7174c29` |

## Licenses and attribution

All four feeds are published under the Creative Commons Attribution 4.0 International license (CC BY 4.0); the
trip tables are adapted from them (reduced to the columns above for one day). Attribution:

- Brisbane: contains data from Translink, Department of Transport and Main Roads, Queensland Government, CC BY 4.0.
- Helsinki: contains data from Helsinki Region Transport (HSL), feed of 2026-12-12, CC BY 4.0.
- Melbourne: contains data from the Department of Transport and Planning, Victoria, CC BY 4.0.
- Montreal: contains data from the Societe de transport de Montreal (STM), CC BY 4.0. STM also publishes its own
  conditions of use for the feed.

The type restrictions of the experiments are not part of the data: they are generated from the trips by
`fleetsize/labels.py` with fixed seeds.
