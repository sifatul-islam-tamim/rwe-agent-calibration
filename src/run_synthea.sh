#!/usr/bin/env bash
# Generate the two Synthea batches used in the study. Run from data/; needs Java 17+ and tools/synthea-with-dependencies.jar.
set -e
OPTS="--exporter.fhir.export=false --exporter.fhir_stu3.export=false --exporter.fhir_dstu2.export=false \
--exporter.hospital.fhir.export=false --exporter.practitioner.fhir.export=false --exporter.ccda.export=false \
--exporter.csv.export=true \
--exporter.csv.included_files=patients.csv,encounters.csv,conditions.csv,medications.csv,observations.csv,allergies.csv,procedures.csv \
--exporter.years_of_history=15 --generate.only_alive_patients=false"
java -Xmx8g -jar ../tools/synthea-with-dependencies.jar -p 30000 -s 20261112 -cs 20261112 -r 20261112 \
  --exporter.baseDirectory=./synthea_out $OPTS Massachusetts > synthea_run.log 2>&1
java -Xmx8g -jar ../tools/synthea-with-dependencies.jar -p 30000 -s 20261113 -cs 20261113 -r 20261112 \
  --exporter.baseDirectory=./synthea_out2 $OPTS Massachusetts > synthea_run2.log 2>&1
