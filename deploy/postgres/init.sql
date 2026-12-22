-- окрема схема й роль для кожного сервісу (database per service на рівні схем)
DO $$
DECLARE s text;
BEGIN
  FOREACH s IN ARRAY ARRAY['identity','registry','decision','synthesis','education'] LOOP
    EXECUTE format('CREATE ROLE %I LOGIN PASSWORD %L', s, s);
    EXECUTE format('CREATE SCHEMA %I AUTHORIZATION %I', s, s);
    EXECUTE format('REVOKE ALL ON SCHEMA %I FROM PUBLIC', s);
  END LOOP;
END $$;
