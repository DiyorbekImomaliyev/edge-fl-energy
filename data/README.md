# Data

Data is **not** stored in Git. Keep it in Drive (`03_Datasets`) and copy it here locally.

- `raw/`: original files, never edited.
- `processed/`: cleaned files produced by code in `src/data/`.

Name files with the Dataset ID from the Dataset Register, for example `D001_deddiag_home01.csv`.

## Low Carbon London (D001)

Smart meter readings for 5,567 London households, 2011 to 2014, every 30 minutes (UK Power Networks, CC BY 4.0).

1. Download `Partitioned LCL Data.zip` (about 760 MB) from the [London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households) and save it as `data/raw/lcl/Partitioned_LCL_Data.zip`.
2. Run `python scripts/prepare_lcl.py --input data/raw/lcl/Partitioned_LCL_Data.zip`.

This writes one hourly file per household to `data/processed/lcl/` (columns `time`, `load_kwh`) and a `D001_lcl_summary.json` that lists the chosen households. The defaults follow Briggs, Fan and Andras (2022): 100 flat-rate homes, January to June 2013. Homes with gaps longer than two hours are left out.

## Pecan Street Dataport, Austin (D002)

Circuit-level power for 25 homes in Austin, Texas, for 2018, every 15 minutes (Pecan Street Inc.). Access needs a free university account, and the licence does not allow sharing the data, so do not put it in Drive or Git. The licence also covers anything prepared from the data (results, tables, figures, run records): keep those on your own computer too, unless Pecan Street gives written permission. Each person needs their own account.

1. Log in at [dataport.pecanstreet.org/academic](https://dataport.pecanstreet.org/academic), download `Austin 15-min` (22.4 MB) and unpack it into `data/raw/pecan/`.
2. Run `python scripts/prepare_pecan.py --input data/raw/pecan/15minute_data_austin/15minute_data_austin.csv`.

This writes one hourly file per household to `data/processed/pecan_austin/` (columns `time`, `load_kwh`) and a `D002_pecan_austin_summary.json`. Household use is `grid` + `solar`. The default period is April to September 2018. Homes with gaps longer than two hours are left out. Adding `--week-fill-hours 24` fills gaps of up to 24 hours from the week before.

The same page has 15-minute files for California (23 homes, one year each between 2014 and 2018), New York (25 homes, May to October 2019) and Puerto Rico (25 homes, September to November 2023). The script reads them with `--input`, `--start`, `--end`, `--out` and `--prefix`; for Puerto Rico add `--pattern "pr_realpower_*"`.

## Ausgrid solar homes, Sydney (D003)

Half-hourly electricity use for 300 homes with rooftop solar in and around Sydney, Australia, 1 July 2010 to 30 June 2013 (Ausgrid, Creative Commons Attribution 3.0 Australia). The data is open, so it may be shared with the team as long as Ausgrid is named as the source.

1. Ausgrid took the files off its own website. Download the archive copy `Ausgrid_solar_home_data.zip` (57 MB) kept by Pierre Haessig at [pierreh.eu/downloads/Ausgrid_solar_home_data.zip](https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip) (linked from [github.com/pierre-haessig/ausgrid-solar-data](https://github.com/pierre-haessig/ausgrid-solar-data)) and unpack it into `data/raw/ausgrid/`.
2. Run `python scripts/prepare_ausgrid.py --input data/raw/ausgrid`.

This writes one hourly file per household to `data/processed/ausgrid/` (columns `time`, `load_kwh`) and a `D003_ausgrid_summary.json`. Household use is general consumption (`GC`) plus controlled load (`CL`, mostly off-peak water heaters); solar generation (`GG`) is metered separately and is not used. The defaults are 100 homes chosen with seed 42, 1 September 2010 to 28 February 2011 (southern spring and summer). All 300 homes are complete for that period. `--homes 0` keeps all 300.

Check: the prepared 2010-2011 year gives a mean of 6,980 kWh and a median of 6,362 kWh per home, the same as the figures in Ausgrid's notes.

## Smart-Grid Smart-City customer trial (D004)

Half-hourly smart meter readings for 13,735 homes in New South Wales, Australia (Sydney, Newcastle and nearby), late 2011 to February 2014 (Australian Government, Creative Commons Attribution 3.0 Australia). This is the largest dataset we have: open, and about a hundred times more homes than London's 100.

1. Download `Electricity Use Interval Reading` (a 1.7 GB 7-Zip file) from [data.gov.au](https://data.gov.au/data/dataset/smart-grid-smart-city-customer-trial-data) and save it as `data/raw/sgsc/cd_interval_reading.csv.7z`. Do not unpack it: the CSV inside is 17.7 GB, and the script reads it as a stream. The same page has the household table (climate zone, dwelling type, air conditioning and more) and the data dictionary.
2. Install the `7zz` command (macOS: `brew install sevenzip`).
3. Optional: `python scripts/prepare_sgsc.py --input data/raw/sgsc/cd_interval_reading.csv.7z --coverage` counts the readings of every home in every month (about 5 minutes) and saves the table, so you can choose another period.
4. Run `python scripts/prepare_sgsc.py --input data/raw/sgsc/cd_interval_reading.csv.7z` (about 5 minutes).

This writes one hourly file per household to `data/processed/sgsc/` (columns `time`, `load_kwh`) and a `D004_sgsc_summary.json`. Household use is general supply plus controlled load; the generation columns are not used. The defaults are 1,000 homes chosen with seed 42, 1 September 2013 to 28 February 2014 (southern spring and summer, the months with the most homes). For that period 13,353 homes have readings and 11,482 are complete; 1,726 have gaps longer than two hours and 145 are zero in more than half of the hours. `--homes 0` writes all complete homes.

The data dictionary does not say whether a reading's time is the start or the end of its half hour. The times are used as written.
