DROP TABLE IF EXISTS complaints_10_lakh;

CREATE TABLE complaints_10_lakh (
    Product LONGTEXT,
    complaint_narrative LONGTEXT
);
LOAD DATA INFILE 'C:/ProgramData/MySQL/MySQL Server 8.0/Uploads/sample_Customer_clean_complaint.csv' 
IGNORE INTO TABLE complaints_5_lakh 
FIELDS TERMINATED BY ',' 
OPTIONALLY ENCLOSED BY '"' 
LINES TERMINATED BY '\r\n' 
IGNORE 1 ROWS
(@val1, @val2) 
SET 
    complaint_narrative = @val1,
    Product = @val2; 
-- Check if data landed correctly
SELECT complaint_narrative, Product 
FROM complaints_5_lakh 
WHERE Product IS NOT NULL 
LIMIT 10;