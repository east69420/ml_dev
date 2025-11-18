import hmac
import json
import base64
#import time
from datetime import datetime, timezone, timedelta
import const as c
import pickle
import logging
import configparser
from contextlib import contextmanager
from contextlib import asynccontextmanager
import aiosmtplib
import aiofiles
import ast  # to read string literals

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import csv
import os
import io
import pandas as pd
import time
import math
from decimal import Decimal
from typing import Optional
import numpy as np
from scipy.stats import norm
from scipy.optimize import newton # determining strike for given delta of put
from math import log10 , floor
# encryption (optional - only needed for specific encryption functions)
try:
    from Cryptodome.Cipher import AES
    from Cryptodome.Random import get_random_bytes
    CRYPTODOME_AVAILABLE = True
except ImportError:
    # Cryptodome not available - encryption functions will be disabled
    AES = None
    get_random_bytes = None
    CRYPTODOME_AVAILABLE = False
    print("Warning: Cryptodome not available. Encryption functions disabled.")
# import hashlib
from base64 import b64encode, b64decode
# stack management and checksum
import zlib
import itertools
import yfinance as yf
N = norm.cdf # for options



# async emailing
log = logging.getLogger(__name__)
log.info("Hello logging: utils is on")


## facilitate life
def registerable(func):
    """Decorator to mark a function as registerable."""
    setattr(func, "_is_registerable", True)  # Use an attribute name convention `_is_registerable`
    return func



## Debuggint tools
def raise_sys_exit():
    raise SystemExit

def interactive_mode():
    try:
        __import__('code').interact(banner="launched interactive mode--- press ctrl+d to exit", exitmsg="exiting interactive mode now", local=dict(globals(), **locals()))

    except SystemExit:
        pass
    except ValueError as e:
        log.debug(f'value error from interactive mode: {e}')

def log_error(e):
    template = "on_error exception of type {0} occurred. Arguments:\n{1!r}"
    error_message = template.format(type(e).__name__, e.args)
    return error_message

## keys and hashing

#encrypt and decrypt files usiing AED 256 (source cryptodome)
def encryptfile(filename, key_location='./my_key.bin'):
    file_exists = os.path.isfile(key_location)
    if file_exists:
        log.error('key file already exists.  Need another filename')
        return

    key = get_random_bytes(32) # Use a stored / generated key
    key_decoded = b64encode(key).decode('utf-8')

    # Save the key to a file
    #file_out = open(key_location, "wb") # wb = write bytes
    file_out = open(key_location, "w") # wb = write bytes
    file_out.write(key_decoded)
    file_out.close()

    # === Encrypt ===
    # Open the input and output files
    buffer_size = 65536 # 64kb
    input_file = open(filename, 'rb')
    output_file = open(filename + '.ENK', 'wb')

    # Create the cipher object and encrypt the data
    cipher_encrypt = AES.new(key, AES.MODE_CFB)

    # Initially write the iv to the output file
    output_file.write(cipher_encrypt.iv)

    # Keep reading the file into the buffer, encrypting then writing to the new file
    buffer = input_file.read(buffer_size)
    while len(buffer) > 0:
        ciphered_bytes = cipher_encrypt.encrypt(buffer)
        output_file.write(ciphered_bytes)
        buffer = input_file.read(buffer_size)

    # Close the input and output files
    input_file.close()
    output_file.close()
    return key_decoded  # store this somewhere


def readenkjson(filename, key_location = './my_key.bin'):
    # === Decrypt ===
    # reads and loads enKrypted json file
    # first we check if a file has been given as key_location,
    # if not, assume its the key
    try:
        file_exists = os.path.isfile(key_location)
        if not file_exists:  # try key directly
            key_from_file = b64decode(key_location)
        else:
            #file_in = open(key_location, "r") # Read string
            file_in = open(key_location, "r") # Read string
            key_from_file = file_in.read() # key is in utf-8 format
            key_from_file = b64decode(key_from_file)
            file_in.close()


        # Open the input and output files
        buffer_size = 65536  # 64kb
        input_file = open(filename, 'rb')

        # Read in the iv
        iv = input_file.read(16)

        # Create the cipher object and encrypt the data
        cipher_encrypt = AES.new(key_from_file, AES.MODE_CFB, iv=iv)

        # Keep reading the file into the buffer, decrypting then writing to the new file
        buffer = input_file.read(buffer_size)
        full = ''

        while len(buffer) > 0:
            decrypted_bytes = cipher_encrypt.decrypt(buffer)
            decrypted_utf8 = decrypted_bytes.decode('utf-8').replace("'", '"')
            full = full + decrypted_utf8
            buffer = input_file.read(buffer_size)

        # Close the input and output files
        input_file.close()

        return json.loads(full) ## remove \n at end
    except Exception as e:
        log.error(f'reading enkoded json prob: {e}', exc_info = True)
        return None


def decryptfile(filename, key_location = './my_key.bin'):
    # === Decrypt ===
    # get key
    file_in = open(key_location, "rb") # Read bytes
    key_from_file = file_in.read() # This key should be the same
    key_from_file = b64decode(key_from_file)
    file_in.close()

    # Open the input and output files
    buffer_size = 65536 # 64kb
    input_file = open(filename, 'rb')
    output_file = open(filename[:-4] + '.DEK', 'wb')

    # Read in the iv
    iv = input_file.read(16)

    # Create the cipher object and encrypt the data
    cipher_encrypt = AES.new(key_from_file, AES.MODE_CFB, iv=iv)

    # Keep reading the file into the buffer, decrypting then writing to the new file
    buffer = input_file.read(buffer_size)
    while len(buffer) > 0:
        decrypted_bytes = cipher_encrypt.decrypt(buffer)
        output_file.write(decrypted_bytes)
        print(decrypted_bytes)
        buffer = input_file.read(buffer_size)

    # Close the input and output files
    input_file.close()
    output_file.close()

def sign(message, secretKey):
    mac = hmac.new(bytes(secretKey, encoding='utf8'), bytes(message, encoding='utf-8'), digestmod='sha256')
    d = mac.digest()
    return base64.b64encode(d)

def pre_hash(timestamp, method, request_path, body):
    return str(timestamp) + str.upper(method) + request_path + body

def get_header(api_key, sign, timestamp, passphrase):
    header = dict()
    header[c.CONTENT_TYPE] = c.APPLICATION_JSON
    header[c.OK_ACCESS_KEY] = api_key
    header[c.OK_ACCESS_SIGN] = sign
    header[c.OK_ACCESS_TIMESTAMP] = str(timestamp)
    header[c.OK_ACCESS_PASSPHRASE] = passphrase

    return header

def parse_params_to_str(params):
    url = '?'
    for key, value in params.items():
        url = url + str(key) + '=' + str(value) + '&'

    return url[0:-1]

def signature(timestamp, method, request_path, body, secret_key):
    if str(body) == '{}' or str(body) == 'None':
        body = ''
    message = str(timestamp) + str.upper(method) + request_path + str(body)
    mac = hmac.new(bytes(secret_key, encoding='utf8'), bytes(message, encoding='utf-8'), digestmod='sha256')
    d = mac.digest()
    return base64.B64encode(d)

def clean_str(data_str):
    # clean string that has small f for False, etc.. from web.  Converts to Dict
    # Clean up the string (remove single quotes around keys and values)
    cleaned_str = data_str.replace("'", '"')

    # Convert the cleaned string to a dictionary
    data_dict = ast.literal_eval(cleaned_str)
    return data_dict


### date/time tools
def get_timestamp():
    now = datetime.now(timezone.utc)
    t = now.isoformat("T", "milliseconds")
    t = t.replace("+00:00", "Z")
    return t


def login_params(timestamp, api_key, passphrase, secret_key):
    """Generate login parameters for OKX API."""
    message = timestamp + 'GET' + '/users/self/verify'
    mac = hmac.new(bytes(secret_key, encoding='utf8'), bytes(message, encoding='utf-8'), digestmod='sha256')
    sign = base64.b64encode(mac.digest()).decode("utf-8")
    return json.dumps({
        "op": "login",
        "args": [{"apiKey": api_key, "passphrase": passphrase, "timestamp": timestamp, "sign": sign}]
    })



## for naming trades
def generate_clordid(side: str, 
                    level: int, 
                    timestamp: Optional[float] = None, 
                    prefix: str = "DRB") -> str:
    """
    Generates compact unique order IDs with:
    - 3 char prefix (configurable)
    - Side indicator (B/S)
    - Level number
    - Base36 encoded 5-char timestamp
    
    Example: DRBS1A3XK2 (Dribble Sell Level 1 + timestamp A3XK2)
    """
    ts = timestamp or time.time()
    # Convert timestamp to base36 (5 chars covers ~6 years with 1-second resolution)
    ts_compact = base36encode(int(ts % (36**5)))
    return f"{prefix}{side[0].upper()}{level}000{ts_compact}"

def base36encode(number: int, padding: int = 5) -> str:
    """Convert number to base36 string with zero padding"""
    chars = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    result = []
    while number > 0:
        number, remainder = divmod(number, 36)
        result.append(chars[remainder])
    return ''.join(reversed(result)).rjust(padding, '0')




def sort_num(n):
    """Convert a string to a number (int or float)."""
    return int(n) if n.isdigit() else float(n)

def human_time(timestamp):
    ts = datetime.fromtimestamp(int(timestamp) / 1000)

    #ts = datetime.strftime('%A %d-%m-%Y, %H:%M:%S')
    return ts

def elapsed_seconds(timestamp):
    elapsed = datetime.now() - (datetime.fromtimestamp(int(timestamp) / 1000))
    elapsed = elapsed.seconds
    return elapsed

def time_to_expiry(expiry):
    # gets mins to UTC expiry time from expiry date in format 230305
    date = datetime(year=int('20' + expiry[0:2]), month = int(expiry[2:4]), day = int(expiry[4:6]), hour = 8)  # TODO: confirm if expiry is noon
    date = date.timestamp()

    dt = datetime.now(timezone.utc)
    utc_time = dt.replace(tzinfo=timezone.utc)
    utc_timestamp = utc_time.timestamp()

    time_to_expiry = date - utc_timestamp
    mins_to_expiry = time_to_expiry / 60
    return mins_to_expiry

def elapsed_ms(ts):
    elapsed = time.time() * 1000 - (ts)
    elapsed = round(elapsed, 0)
    return elapsed

def calc_days_rem(product):
    expiry = product[-6:]
    date = datetime(year=int('20' + expiry[0:2]), month = int(expiry[2:4]), day = int(expiry[4:6]), hour = 8, tzinfo=timezone.utc)

    # Get current UTC time
    current_utc_time = datetime.now(timezone.utc)

    days_rem = date - current_utc_time
    days_rem = round(days_rem.total_seconds()/(60*60*24),5)
    #ays_rem = (days_rem.seconds)
    return days_rem

def calc_days_rem_expiry(expiry):
    date = datetime(year=int('20' + expiry[0:2]), month = int(expiry[2:4]), day = int(expiry[4:6]), hour = 8, tzinfo=timezone.utc)  # TODO: confirm if expiry is noon

    current_utc_time = datetime.now(timezone.utc)

    days_rem = date - current_utc_time
    days_rem = round(days_rem.total_seconds()/(60*60*24),5)
    #ays_rem = (days_rem.seconds)
    return days_rem

def calc_days_rem_direct(expiry):
    try:
        days_rem = expiry - datetime.now()
        days_rem = round(days_rem.total_seconds()/(60*60*24),5)
        #ays_rem = (days_rem.seconds)
        return days_rem
    except Exception as e:
        log.error(f'calc days rem direct: {e}')

def convert_to_date(expiry):
    try:
        date = datetime(year=int('20' + expiry[0:2]), month = int(expiry[2:4]), day = int(expiry[4:6]), hour = 12)  # TODO: confirm if expiry is noon
        return date
    except Exception as e:
        log.error(f'convert to date: {e} input was {expiry}')

def get_tom_date():

    tom = datetime.now() + timedelta(days=1)
    tom = datetime(tom.year, tom.month, tom.day, 12, 0, 0) # adjust the time to match expiries
    return tom


## read/write

def write_this(this, file_name, dir_name='.', add_time=True):
    """
    Appends data to a CSV file.  Creates the file if it doesn't exist.

    Args:
        this: The data to write. Can be a dictionary, a list of dictionaries, or a list.
        file_name: The name of the CSV file to write to.
        dir_name: The directory to write the file to. Defaults to the current directory.
        add_time: Whether to add a timestamp to each row. Defaults to True.
    """
    header_present = False  # Flag to track if the header has been written for list of dicts

    try:
        logfile = os.path.join(dir_name, file_name)
        file_exists = os.path.isfile(logfile)

        # Function to write a single dictionary row
        def write_as_dict(row):
            nonlocal header_present  # Access the outer scope variable

            with open(logfile, 'a', newline='') as f: #Added newline='' to prevent empty rows
                if add_time:
                    time_now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")  # Format timestamp
                    row_wStamp = {'time': time_now, **row}
                else:
                    row_wStamp = row

                w = csv.DictWriter(f, row_wStamp.keys())
                if not file_exists and not header_present:
                    w.writeheader()
                    header_present = True  # set header present to true, so it will not be written again
                w.writerow(row_wStamp)


        if isinstance(this, dict):
            write_as_dict(this)  # Write a single dictionary

        elif isinstance(this, list):
            if len(this) > 0 and isinstance(this[0], dict):  # Check for list of dictionaries
                for row in this:
                   write_as_dict(row)

            else:  # Assume it's a simple list
                with open(logfile, 'a', newline='') as f: #Added newline='' to prevent empty rows
                    if add_time:
                        time_now = datetime.now().strftime("%d/%m/%Y %H:%M:%S") #Format timestamp
                        save_row = [time_now] + this
                    else:
                        save_row = this

                    w = csv.writer(f)
                    if not file_exists:  #Write header if the file does not exist.
                        w.writerow(['time'] + [f'column_{i+1}' for i in range(len(this))]) if add_time else w.writerow([f'column_{i+1}' for i in range(len(this))])
                    w.writerow(save_row)

    except Exception as e:
        log.error(f'Error writing: {this} to {logfile} as {e}', exc_info=True)  #Include exc_info for full traceback


async def read_csv_async(file_path):
    async with aiofiles.open(file_path, 'r') as f:
        content = await f.read()
    df = pd.read_csv(pd.io.common.StringIO(content))
    #df.set_index('ts', inplace=True)
    return df

def check_timestamp_consistency(df):
    inconsistent_entries = []
    expected_format = '%Y-%m-%d %H:%M:%S'

    for i, index_value in enumerate(df.index):
        if not isinstance(index_value, pd.Timestamp):
            inconsistent_entries.append((i, index_value, type(index_value).__name__))
        else:
            try:
                # Convert timestamp to string in the expected format
                timestamp_str = index_value.strftime(expected_format)
                # Try parsing it back to ensure it matches the expected format
                pd.to_datetime(timestamp_str, format=expected_format)
            except ValueError:
                inconsistent_entries.append((i, index_value, "Incorrect format"))

    if inconsistent_entries:
        log.error(f"Found {len(inconsistent_entries)} inconsistent index entries:")
        for i, value, issue in inconsistent_entries:
            log.error(f"  Row {i}: {value} (Issue: {issue})")
        raise ValueError("Inconsistent index entries found in the DataFrame")
    else:
        log.info('check_timestamp_consistency> looks good')


def check_index_types(df, df_name):
    index_types = df.index.map(type)
    type_counts = index_types.value_counts()
    log.info(f"Index types in {df_name}:")
    for index_type, count in type_counts.items():
        log.info(f"  {index_type.__name__}: {count}")
    if len(type_counts) > 1:
        log.warning(f"Mixed index types found in {df_name}")
        for i, (index_value, index_type) in enumerate(zip(df.index, index_types)):
            if index_type != pd.Timestamp:
                log.warning(f"Non-Timestamp index at position {i}: {index_value} (Type: {index_type.__name__})")


import pandas as pd
import os
import aiofiles
import logging

log = logging.getLogger(__name__)

async def update_csv_async(original_file_path, new_df):
    """
    Reads an existing CSV file, compares it to a new DataFrame, and appends incremental data.
    Adds a check for missing hourly data in the concatenated DataFrame.
    """
    try:
        log.debug(f'update_csv_async> running, file: {original_file_path}')

        # Ensure new_df index is datetime
        new_df.index = pd.to_datetime(new_df.index)
        check_timestamp_consistency(new_df)
        check_index_types(new_df, "new_df")

        file_exists = os.path.isfile(original_file_path)
        if file_exists:
            original_df = await read_csv_async(original_file_path)

            # Set 'ts' as index and parse as datetime
            original_df.set_index('ts', inplace=True)
            original_df.index = pd.to_datetime(original_df.index)

            check_index_types(original_df, "original_df after processing")

            log.debug(f'original_df start/end = {original_df.index[0]}/{original_df.index[-1]} len={len(original_df)}')
            log.debug(f'new_df start/end = {new_df.index[0]}/{new_df.index[-1]} len={len(new_df)}')

            # Combine DataFrames
            if not original_df.empty and not new_df.empty:
                combined_df = pd.concat([original_df, new_df])
            elif original_df.empty:
                combined_df = new_df
            elif new_df.empty:
                combined_df = original_df
            else:
                combined_df = pd.DataFrame()

            # Remove duplicates and sort, trusting new_df data over original_df
            if not combined_df.empty:
                combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
                combined_df = combined_df.sort_index()
                check_index_types(combined_df, "combined_df after processing")

                # Check for missing hourly data
                start_time = combined_df.index.min()
                end_time = combined_df.index.max()
                expected_hours = (end_time - start_time).total_seconds() // 3600 + 1
                actual_hours = len(combined_df)

                if actual_hours != expected_hours:
                    missing_hours = pd.date_range(start=start_time, end=end_time, freq='h', inclusive='both').difference(combined_df.index)

                    log.warning(f"Missing hourly data detected. Expected {expected_hours} hours, found {actual_hours} hours.")
                    #log.warning(f"Missing timestamps: {missing_hours}")
                else:
                    log.info("No missing hourly data detected.")

                changes_made = len(combined_df) != len(original_df)
                if changes_made:
                    log.debug(f'Changes made: {len(combined_df) - len(original_df)} rows added/updated')
                    log.debug(f'Final df start/end = {combined_df.index[0]}/{combined_df.index[-1]} len={len(combined_df)}')
                    async with aiofiles.open(original_file_path, 'w') as f:
                        await f.write(combined_df.to_csv(index=True))
                else:
                    log.debug(f'update_csv_async> no changes needed')

                return combined_df
            else:
                log.warning("Both original_df and new_df are empty. No data to process.")
                return pd.DataFrame()

        else:
            log.info(f'update_csv_async> no file found, will create new one')
            async with aiofiles.open(original_file_path, 'w') as f:
                await f.write(new_df.to_csv(index=True))

            return new_df

    except Exception as e:
        log.error(f"Error in update_csv_async: {str(e)}", exc_info=True)
        raise


def check_timestamp_consistency(df):
    """
    Checks if the DataFrame index is monotonically increasing and has no duplicates.
    """
    if not df.index.is_monotonic_increasing:
        log.warning("DataFrame index is not monotonically increasing.")
    if df.index.duplicated().any():
        log.warning("DataFrame index contains duplicates.")

def check_index_types(df, df_name):
    """
    Checks if the DataFrame index is of type datetime.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        log.warning(f"{df_name} index is not of type DatetimeIndex.")

async def read_csv_async(file_path):
    """
    Asynchronously reads a CSV file into a DataFrame.
    """
    async with aiofiles.open(file_path, mode='r') as f:
        content = await f.read()
    return pd.read_csv(io.StringIO(content))


async def update_csv_async_orig(original_file_path, new_df):
    ## reads exising csv file and compares to new DF
    ## updates new data into original file by appending incremental info
    ## note: new df comes with index as ts

    try:
        log.info(f'update_csv_async> running, file: {original_file_path}')

        # Ensure new_df index is datetime
        new_df.index = pd.to_datetime(new_df.index)
        check_timestamp_consistency(new_df)
        check_index_types(new_df, "new_df")

        file_exists = os.path.isfile(original_file_path)
        if file_exists:
            original_df = await read_csv_async(original_file_path)

            # Name the first column 'ts', set it as index, and parse as datetime
            #original_df.rename(columns={original_df.columns[0]: 'ts'}, inplace=True)
            original_df.set_index('ts', inplace=True)
            original_df.index = pd.to_datetime(original_df.index)

            check_index_types(original_df, "original_df after processing")

            log.debug(f'original_df start/end = {original_df.index[0]}/{original_df.index[-1]} len={len(original_df)}')
            log.debug(f'new_df start/end = {new_df.index[0]}/{new_df.index[-1]} len={len(new_df)}')

            # Combine DataFrames
            combined_df = pd.concat([original_df, new_df])

            # Remove duplicates and sort, trusting new_df data over original_df
            combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
            combined_df = combined_df.sort_index()
            check_index_types(combined_df, "combined_df after processing")

            changes_made = len(combined_df) != len(original_df)
            if changes_made:
                log.debug(f'Changes made: {len(combined_df) - len(original_df)} rows added/updated')
                log.debug(f'Final df start/end = {combined_df.index[0]}/{combined_df.index[-1]} len={len(combined_df)}')
                async with aiofiles.open(original_file_path, 'w') as f:
                    await f.write(combined_df.to_csv(index=True))

            else:
                log.debug(f'update_csv_async> no changes needed')

            return combined_df

        else:
            log.info(f'update_csv_async> no file found, will create new one')
            async with aiofiles.open(original_file_path, 'w') as f:
                await f.write(new_df.to_csv(index=True))

            return new_df

    except Exception as e:
        log.error(f"Error in update_csv_async: {str(e)}", exc_info=True)
        raise



async def write_this_async(this, file_name, dir_name='.', add_time=True):
    ## async writer for dict and lists
    log.debug(f'write_as_dict> writing...')
    
    logfile = os.path.join(dir_name, file_name)
    file_exists = os.path.isfile(logfile)
    log.debug(f'write_as_dict> file exists: {file_exists}')

    async def write_as_dict():

        async with aiofiles.open(logfile, 'a') as f:
            if add_time:  # option to include timestamp
                time_now = datetime.now()
                time_now_str = time_now.strftime("%d/%m/%Y %H:%M:%S")  # ignore milliseconds

                dt_now = {'time': time_now_str}
                save_row = {**dt_now, **this}  # just combines the two dictionaries
            else:
                save_row = this  # just combines the two dictionaries

            w = csv.DictWriter(f, save_row.keys())

            if not file_exists:
                log.info(f'write_this_async> file does not exist -> writing header')
                await w.writeheader()  # file doesn't exist yet, write a header

            await w.writerow(save_row)

    try:
        if type(this) == dict:
            await write_as_dict()

        elif type(this) == list:
            if type(this[0]) == dict:  # if we have a list of dicts
                async with aiofiles.open(logfile, 'a') as f:
                    for row in this:
                        if add_time:  # option to include timestamp
                            dt_now = {'time': datetime.now().strftime("%d/%m/%Y %H:%M:%S")}
                            row_w_stamp = {**dt_now, **row}  # just combines the two dictionaries
                        else:
                            row_w_stamp = row  # just combines the two dictionaries

                        w = csv.DictWriter(f, row_w_stamp.keys())
                        if not file_exists and not header_present:
                            await w.writeheader()  # file doesn't exist yet, write a header
                            header_present = True

                        await w.writerow(row_w_stamp)

            else:
                async with aiofiles.open(logfile, 'a') as f:
                    if add_time:  # option to include timestamp
                        save_row = [datetime.now().strftime("%d/%m/%Y %H:%M:%S")] + this  # just combines the two dictionaries
                    else:
                        save_row = this

                    w = csv.writer(f)
                    await w.writerow(save_row)

    except Exception as e:
        log.error(f'error writing: {this} as {e}')


def cprint(data):
  """
  Prints a dictionary as a regular dict, but converts numpy numbers to standard Python numbers.

  Args:
    data (dict): The dictionary to print.
  """
  def convert_value(value):
    if isinstance(value, (np.float64, np.float32)):
      return float(value)
    elif isinstance(value, (np.int64, np.int32)):
      return int(value)
    elif isinstance(value, dict):
      return {k: convert_value(v) for k, v in value.items()}
    elif hasattr(value, '__dict__'): # Handle objects with attributes
        return {k: convert_value(v) for k, v in value.__dict__.items()}
    else:
      return value

  cleaned_data = convert_value(data)  # Process the entire dictionary
  return cleaned_data

def pprint(data, indent=0, num_format=".3f", width=100):
    """
    Prints a dictionary in a more compact and readable format, utilizing screen width.

    Args:
        data (dict): The dictionary to print.
        indent (int): The current indentation level.
        num_format (str): Format string for numbers, e.g., ".3f" for 3 decimal places.
        width (int):  Maximum characters per line. If None, uses terminal width.
    """
    def format_value(value, num_format):
        """Formats a value for printing, handling different types."""
        if isinstance(value, (np.float64, np.float32, float)):
            return f"{value:{num_format}}"
        elif isinstance(value, (np.int64, np.int32, int)):
            return str(value)
        elif value is None:
            return "None"
        else:
            return str(value)


    if isinstance(data, dict):
        items = list(data.items())
        for i, (key, value) in enumerate(items):
            line_prefix = '  ' * indent + str(key) + ":"

            if isinstance(value, dict) or hasattr(value, '__dict__'):
                print(line_prefix)
                pprint(value if isinstance(value, dict) else value.__dict__, indent + 1, num_format, width)  # Recursive call
            else:
                # Try to fit the value on the same line as the key
                value_str = format_value(value, num_format)
                combined_line = line_prefix + " " + value_str
                if len(combined_line) <= width:
                    print(combined_line)
                else:
                    print(line_prefix)
                    print('  ' * (indent + 1) + value_str)
    else:
        # Handle non-dictionary data (shouldn't usually happen at top level, but for recursion)
        print('  ' * indent + format_value(data, num_format))





# saving objects (dicts, etc)
def save_obj(obj, name, location = './'):
    with open(location + name + '.pkl', 'wb') as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)

def load_obj(name, location = './'):
    with open(location + name + '.pkl', 'rb') as f:
        return pickle.load(f)

# Options

def _extract_strike_from_instid(instId: str) -> float:
    """
    Extract the strike price from an option instrument ID.

    Args:
        instId: The instrument ID (e.g., 'BTC-USD-250113-96000-C').

    Returns:
        The strike price as a float.
    """
    try:
        # Split the instrument ID by '-'
        parts = instId.split('-')
        if len(parts) >= 4:  # Ensure there are at least 4 parts
            strike_str = parts[3]  # Strike is now the 4th part
            return float(Decimal(strike_str))
        else:
            log.warning(f"Invalid instrument ID format: {instId}")
            return 0.0
    except Exception as e:
        log.error(f"Error extracting strike from {instId}: {str(e)}")
        return 0.0


def bs_px(S, K, T, r, vol):
    sf = 4
    try:
        if T > 0:
            d1 = (np.log(S / K) + (r + 0.5*vol**2)*T) / (vol * np.sqrt(T))
            d2 = d1 - vol * np.sqrt(T)
            bs_call = round(S * norm.cdf(d1) - np.exp(-r * T) * K * norm.cdf(d2), sf)
            bs_put = round(norm.cdf(-d2) * K * np.exp(-r * T) - (norm.cdf(-d1) * S), sf)
            delta_call = round(np.exp(-r * T) * norm.cdf(d1), sf)
            delta_put = round(np.exp(-r * T) * (norm.cdf(d1) -1), sf)

            return bs_call, bs_put, delta_call, delta_put
        else:
            log.error(f'bs_call>Invalid value for T')
            return None, None, None, None

    except Exception as e:
        log.error(f'{e} used {S, K, T, r, vol}')
        return None, None, None, None


def bs_call(S, K, T, r, vol):

    try:
        if T > 0:
            d1 = (np.log(S/K) + (r + 0.5*vol**2)*T) / (vol*np.sqrt(T))
            d2 = d1 - vol * np.sqrt(T)
            bs_call = S * norm.cdf(d1) - np.exp(-r * T) * K * norm.cdf(d2)
            delta_call = round(np.exp(-r * T) * norm.cdf(d1), 6)

            return bs_call, delta_call
        else:
            log.error(f'bs_call>Invalid value for T')
            return None, None

    except Exception as e:
        log.error(e)





def bs_put(S, K, T, r, vol):
    try:
        if T > 0:
            d1 = (np.log(S / K) + (r + 0.5 * vol**2) * T) / (vol * np.sqrt(T))
            d2 = d1 - vol * np.sqrt(T)
            bs_put = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            delta_put = -np.exp(-r * T) * norm.cdf(-d1)
            gamma = np.exp(-r * T) * norm.pdf(d1) / (S * vol * np.sqrt(T))

            return bs_put, delta_put, gamma
        else:
            log.error(f'bs_put>Invalid value for T')
            return None, None, None

    except Exception as e:
        log.error(f'{e} used {S, K, T, r, vol}')
        return None, None, None

## get strike price for given delta (prob of excercise)
def find_strike_for_delta(S, T, r, vol, delta_target):
    # Initial guess for the strike price
    initial_guess = S * np.exp(r * T)

    # Use Newton's method to find the strike price
    strike_price = newton(bs_put_delta, initial_guess, args=(S, T, r, vol, delta_target))
    return strike_price

def find_vol(target_value, S, K, T, r, *args):
    MAX_ITERATIONS = 200
    PRECISION = 1.0e-5
    sigma = 0.5
    for i in range(0, MAX_ITERATIONS):
        price = bs_call(S, K, T, r, sigma)

        vega = bs_vega(S, K, T, r, sigma)
        diff = target_value - price  # our root
        if (abs(diff) < PRECISION):
            return sigma
        sigma = sigma + diff/vega # f(x) / f'(x)
    return sigma # value wasn't found, return best guess so far

# Send email
# utils.py (corrected)


def send_email(subject="subject=", body="body=", receiver_address=None):
    log.debug(f'send_email> sending...')
    import configparser
    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText
    config = configparser.RawConfigParser()
    config.read('.orion_rc')

    mail_content = body

    # The mail addresses and password
    sender_address = config['email']['sender_address']
    sender_pass = config['email']['sender_pass']

    if receiver_address is None:
        receiver_address = [config['email']['receiver_address']]  # Make it a list
    elif isinstance(receiver_address, str):
        # If it's a comma-separated string, convert it to a list
        receiver_address = [email.strip() for email in receiver_address.split(',')]

    try:
        # Create SMTP session for sending the mail
        session = smtplib.SMTP('smtp.gmail.com', 587)  # use gmail with port
        session.starttls()  # enable security
        session.login(sender_address, sender_pass)  # login with mail_id and password


        for recipient in receiver_address:
            # Setup the MIME *inside* the loop
            message = MIMEMultipart()  # Create a *new* message for each recipient
            message['From'] = sender_address
            message['To'] = recipient  # Set 'To' to the *single* recipient
            message['Subject'] = subject
            message.attach(MIMEText(mail_content, 'plain'))

            log.info(f"Sending to {recipient}")
            text = message.as_string()
            session.sendmail(sender_address, recipient, text)  # Send to *one* recipient at a time

        session.quit()
        log.info('Email Sent')

    except Exception as e:
        log.error(f"Error sending email: {e}")
        raise  # Re-raise the exception so it's not hidden


async def send_email_async(subject="subject", body="body", textType='plain', **params):
    try:
        log.debug(f'send_email_async> sending...')

        # Read email configuration from a file (e.g., .orion_rc)
        config = configparser.RawConfigParser()
        config.read('.orion_rc')

        # The mail addresses and password
        sender_address = config.get('email', 'sender_address')
        sender_pass = config.get('email', 'sender_pass')
        receiver_address = config.get('email', 'receiver_address')

        MAIL_PARAMS = {'TLS': True, 'host': 'smtp.gmail.com', 'password': sender_pass, 'user': sender_address, 'port': 587}

        # Make sure data is in str format
        subject = str(subject)
        body = str(body)

        # Default Parameters
        cc = params.get("cc", [])
        bcc = params.get("bcc", [])
        mail_params = params.get("mail_params", MAIL_PARAMS)

        # Prepare Message
        msg = MIMEMultipart()
        msg.preamble = subject
        msg['Subject'] = subject
        msg['From'] = sender_address
        msg['To'] = receiver_address  # ', '.join(receiver_address)
        if cc:
            msg['Cc'] = ', '.join(cc)
        if bcc:
            msg['Bcc'] = ', '.join(bcc)

        msg.attach(MIMEText(body, textType, 'utf-8'))

        # Contact SMTP server and send Message
        isSSL = mail_params.get('SSL', False)
        isTLS = mail_params.get('TLS', False)
        host = mail_params.get('host', 'localhost')
        port = mail_params.get('port', 587)  # Using default 587 for TLS

        smtp = aiosmtplib.SMTP(hostname=host, port=port, start_tls=isTLS, use_tls=isSSL)
        await smtp.connect()
        await smtp.login(mail_params['user'], mail_params['password'])
        await smtp.send_message(msg)
        await smtp.quit()

    except Exception as e:
        log.error(f"Error sending email: {e}")




async def send_email_warning(conn_obj, subject=' '):
    ## send en email if email warning period has elapsed, details are standardised

    nw = datetime.now()
    if (nw > conn_obj.timers['warnings_next_ts']):
        try:
            _body = f"eq= {conn_obj.risk[conn_obj.ccy]['eq']} Risk = {conn_obj.blotter[conn_obj.ccy]['risk']['portDeltaCoin']}\n prev risk= {conn_obj.trading_dets['sigEvents']['last_delta_snap']['portDeltaCoin']}"
        except KeyError:
            _body = 'some data may be missing'

        await send_email_async(subject=subject, body=_body)
        conn_obj.timers['warnings_next_ts'] = nw + (datetime.min - nw) % timedelta(minutes=conn_obj.timer_defaults['warning_period'])
        log.info(f'sent email_warning {subject}')


# ========================================================================================
# SIMPLEX CHAT MESSAGING FUNCTIONS
# ========================================================================================

def send_simplex_message(message: str, contact_name: str = None, config_path: str = None):
    """
    Send a message via Simplex Chat to your mobile device.
    
    Args:
        message (str): The message content to send
        contact_name (str, optional): Name of the contact to send to. If None, sends to the first available contact.
        config_path (str, optional): Path to simplex chat config directory. If None, uses default.
    
    Returns:
        dict: Result with success status and message
    """
    try:
        import subprocess
        import json
        
        # Prepare the command - use -e flag for direct execution
        cmd = ['/home/east/.local/bin/simplex-chat', '-e']
        
        # Add the message with @contact format
        if contact_name:
            cmd.append(f'@{contact_name} {message}')
        else:
            # Default to Aldeberan_1 if no contact specified
            cmd.append(f'@Aldeberan {message}')
        
        # Execute the command
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30  # 30 second timeout
        )
        
        if result.returncode == 0:
            log.info(f"Simplex message sent successfully: {message[:50]}...")
            return {"success": True, "message": "Message sent successfully"}
        else:
            log.error(f"Failed to send Simplex message: {result.stderr}")
            return {"success": False, "message": f"Failed to send: {result.stderr}"}
            
    except subprocess.TimeoutExpired:
        log.error("Simplex message sending timed out")
        return {"success": False, "message": "Message sending timed out"}
    except Exception as e:
        log.error(f"Error sending Simplex message: {e}")
        return {"success": False, "message": f"Error: {str(e)}"}


async def send_simplex_message_async(message: str, contact_name: str = None, config_path: str = None):
    """
    Async version of send_simplex_message for use in async contexts.
    
    Args:
        message (str): The message content to send
        contact_name (str, optional): Name of the contact to send to
        config_path (str, optional): Path to simplex chat config directory
        
    Returns:
        dict: Result with success status and message
    """
    try:
        import asyncio
        
        # Prepare the command - use -e flag for direct execution
        cmd = ['/home/east/.local/bin/simplex-chat', '-e']
        
        # Add the message with @contact format
        if contact_name:
            cmd.append(f'@{contact_name} {message}')
        else:
            # Default to Aldeberan if no contact specified
            cmd.append(f'@Aldeberan {message}')
        
        # Execute the command asynchronously
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
        
        if process.returncode == 0:
            log.info(f"Simplex message sent successfully (async): {message[:50]}...")
            return {"success": True, "message": "Message sent successfully"}
        else:
            log.error(f"Failed to send Simplex message (async): {stderr.decode()}")
            return {"success": False, "message": f"Failed to send: {stderr.decode()}"}
            
    except asyncio.TimeoutError:
        log.error("Simplex message sending timed out (async)")
        return {"success": False, "message": "Message sending timed out"}
    except Exception as e:
        log.error(f"Error sending Simplex message (async): {e}")
        return {"success": False, "message": f"Error: {str(e)}"}


def send_orion_alert(alert_type: str, message: str, include_timestamp: bool = True):
    """
    Send a formatted Orion trading alert via Simplex Chat.
    
    Args:
        alert_type (str): Type of alert (PRICE, SURGE, PNL, MARGIN, STRIKE, DELTA, etc.)
        message (str): The alert message content
        include_timestamp (bool): Whether to include timestamp in the message
        
    Returns:
        dict: Result with success status and message
    """
    try:
        # Format the alert message
        timestamp = datetime.now().strftime("%H:%M:%S") if include_timestamp else ""
        emoji_map = {
            "PRICE": "💰",
            "SURGE": "🚀", 
            "PNL": "💰",
            "MARGIN": "⚠️",
            "STRIKE": "🎯",
            "DELTA": "🔺",
            "HEARTBEAT": "💓",
            "STARTUP": "🚀",
            "ERROR": "❌",
            "SUCCESS": "✅",
            "WARNING": "⚠️"
        }
        
        emoji = emoji_map.get(alert_type.upper(), "🔔")
        
        if include_timestamp:
            formatted_message = f"{emoji} ORION {alert_type.upper()} [{timestamp}]\n{message}"
        else:
            formatted_message = f"{emoji} ORION {alert_type.upper()}\n{message}"
        
        # Send the message
        result = send_simplex_message(formatted_message)
        
        if result["success"]:
            log.info(f"Orion alert sent via Simplex: {alert_type}")
        else:
            log.error(f"Failed to send Orion alert: {result['message']}")
            
        return result
        
    except Exception as e:
        log.error(f"Error sending Orion alert: {e}")
        return {"success": False, "message": f"Error: {str(e)}"}


async def send_orion_alert_async(alert_type: str, message: str, include_timestamp: bool = True):
    """
    Async version of send_orion_alert for use in async contexts.
    
    Args:
        alert_type (str): Type of alert (PRICE, SURGE, PNL, MARGIN, STRIKE, DELTA, etc.)
        message (str): The alert message content
        include_timestamp (bool): Whether to include timestamp in the message
        
    Returns:
        dict: Result with success status and message
    """
    try:
        # Format the alert message
        timestamp = datetime.now().strftime("%H:%M:%S") if include_timestamp else ""
        emoji_map = {
            "PRICE": "💰",
            "SURGE": "🚀", 
            "PNL": "💰",
            "MARGIN": "⚠️",
            "STRIKE": "🎯",
            "DELTA": "🔺",
            "HEARTBEAT": "💓",
            "STARTUP": "🚀",
            "ERROR": "❌",
            "SUCCESS": "✅",
            "WARNING": "⚠️"
        }
        
        emoji = emoji_map.get(alert_type.upper(), "🔔")
        
        if include_timestamp:
            formatted_message = f"{emoji} ORION {alert_type.upper()} [{timestamp}]\n{message}"
        else:
            formatted_message = f"{emoji} ORION {alert_type.upper()}\n{message}"
        
        # Send the message
        result = await send_simplex_message_async(formatted_message)
        
        if result["success"]:
            log.info(f"Orion alert sent via Simplex (async): {alert_type}")
        else:
            log.error(f"Failed to send Orion alert (async): {result['message']}")
            
        return result
        
    except Exception as e:
        log.error(f"Error sending Orion alert (async): {e}")
        return {"success": False, "message": f"Error: {str(e)}"}


class TimerError(Exception):
    """An exception used to report errors in use of Timer class"""

class eztimer:
    def __init__(self, text="{:0,.4f}ms", sample=1000, ignore_restarts=True, name='timer'):
        self.name = name
        self.timer = 0
        self._start_time = None
        self._prev_start_time = None
        self.text = text
        self.elapsed = None
        self.counts = 0
        self.incomplete_counts = 0
        self.mean = None
        self.min = None
        self.max = None
        #self.sd = None  # standard deviation
        self.sample = sample  # takes a sample size for averaging
        self.ignore_restarts = ignore_restarts

    def start(self):
        if self._start_time is not None and self.ignore_restarts is False:
            # if timer is already running and you try to start it again, you can choose to ignore
            #log.error('Timer is running.  Use stop() to stop it')
            raise TimerError(f"Timer is running.  Use .stop() to stop it")

        elif self._start_time is not None and self.ignore_restarts is True:
            self.incomplete_counts += 1

            self._start_time = time.perf_counter_ns()

            # we use the previous start_time and ignore this one.  This is useful in situations
            # where a loop may have errors and does not complete, but you want to measure those incompletions
            # as part of performance

        elif self._start_time is None:
            self._start_time = time.perf_counter_ns()

            if not self._prev_start_time: # make sure theres a prev _start time for any calcs
                self._prev_start_time = self._start_time

    def stop(self):
        if self._start_time is None:
            #log.error('Timer is not running.  Use start() to start()')
            raise TimeoutError(f"Timer is not running.  Use .start() to start") # better to keep this silent
        # stop timer and report elapsed time
        elif self._start_time is not None:
            elapsed_time = (time.perf_counter_ns() - self._start_time) / 1e6  # convert back to milliseconds from nanoseconds

            self._prev_start_time = self._start_time # save previous incase needed to test
            self._start_time = None
            # Use the user provided string as the output string
            #print("")
            self.text = self.text.format(elapsed_time)
            self.timer += elapsed_time

            self.elapsed = round(elapsed_time, 1)
            # Add times measured by the same timers

            if not self.min:
                self.min = self.elapsed
            if not self.max:
                self.max = self.elapsed

            if self.elapsed > self.max:
                self.max = self.elapsed
            elif self.elapsed < self.min:
                self.min = self.elapsed

            self.counts += 1

            self.mean = round((self.timer / self.counts), 1)  # get mean

            if self.counts >= self.sample:
                # sample size reached
                #self.per_incomplete = round(100*(self.incomplete_counts / self.sample), 2) # percentage incomplete
                self.max, self.min, self.timer = None, None, 0 # reset coutners
                self.counts = 1  # reset counters
                self.incomplete_counts = 0 # reset counters

            return round(elapsed_time, 1)



class latency_timer:
    def __init__(self, text="{:0,.4f}ms", sample=1000, name = 'latency_timer'):
        # this will compare ts(stop) to last ts(start)

        self.name = name
        self.ts = None # this is timestamp from server
        self.timer = 0
        self._start_time = None
        self.text = text
        self.elapsed = None
        self.counts = 0
        self.mean = None
        self.min = None
        self.max = None
        #self.sd = None  # standard deviation
        self.sample = sample  # takes a sample size for averaging

        # initialise
        # if no prev time stamp, then current one is start

    def update(self, ts):
        try:

            self.ts = int(ts)
            self.elapsed = round((time.time() * 1000) - self.ts, 1)

            # reset start time
            self.text = self.text.format(self.elapsed)
            self.timer += self.elapsed

            # Add times measured by the same timers

            if not self.min:
                self.min = self.elapsed
            if not self.max:
                self.max = self.elapsed

            if self.elapsed > self.max:
                self.max = self.elapsed
            elif self.elapsed < self.min:
                self.min = self.elapsed

            self.counts += 1

            self.mean = round((self.timer / self.counts), 1)  # get mean

            if self.counts >= self.sample:  # burn first data point as it is usuallyu very long compared to reast
                # sample size reached
                #self.per_incomplete = round(100*(self.incomplete_counts / self.sample), 2) # percentage incomplete
                self.max, self.min, self.timer = None, None, 0 # reset coutners
                self.counts = 0  # reset counters

        #return round(self.elapsed, 2)
        except Exception as e:
            log.error(f'timer error: {e}', exc_info=True)
            return 0

class RequestsTimer:
    def __init__(self, period=2000, max_requests=300, name='req_timer'):
        """
        Tracks the number of requests/orders sent within a specified period.

        Args:
            period (int): The time period in milliseconds (default: 2000 ms).
            max_requests (int): The maximum number of requests allowed per period (default: 300).
            name (str): Name of the timer for logging/debugging purposes.
        """
        self.name = name
        self.period = period  # Time period in milliseconds
        self.max_requests = max_requests  # Maximum allowed requests per period

        self.start_stamp = None
        self.last_stamp = None
        self.total_elapsed = 0
        self.elapsed = 0  # Time since last update
        self.counts = 0  # Number of requests sent in the current period

    def reset(self, now):
        """
        Resets the timer for a new period.
        """
        self.elapsed = self.total_elapsed = self.total_elapsed % self.period  # Get remainder for current period
        self.start_stamp = now - (self.elapsed * 1e6)  # Adjust start time for the new period
        self.counts = 0  # Reset the request count

    def update(self, n=1):
        """
        Updates the timer with the number of requests sent.

        Args:
            n (int): Number of requests/orders to add (default: 1).
        """
        try:
            now = time.perf_counter_ns()

            if not self.start_stamp:
                # First update sets the initial start time
                self.last_stamp = now
                self.start_stamp = now

            self.elapsed = (now - self.last_stamp) / 1e6  # Time in ms since last update
            self.total_elapsed = (now - self.start_stamp) / 1e6  # Time in ms since the start of the period
            self.last_stamp = now

            if self.total_elapsed >= self.period:
                # If the period has elapsed, reset the timer
                self.reset(now)

            self.counts += n  # Add the number of requests/orders sent

        except Exception as e:
            log.error(f'{self.name} error: {e}', exc_info=True)

    def remaining_orders(self):
        """
        Calculates the remaining number of orders that can be sent in the current period.

        Returns:
            int: Number of remaining orders.
        """
        return max(0, self.max_requests - self.counts)

    def remaining_time(self):
        """
        Calculates the remaining time in the current period.

        Returns:
            float: Remaining time in milliseconds.
        """
        return max(0, self.period - self.total_elapsed)

    def status(self):
        """
        Provides a summary of the current timer status.

        Returns:
            dict: A dictionary containing elapsed time, remaining time, sent orders, and remaining orders.
        """
        return {
            "elapsed_time_ms": round(self.total_elapsed, 1),
            "remaining_time_ms": round(self.remaining_time(), 1),
            "sent_orders": self.counts,
            "remaining_orders": self.remaining_orders(),
        }

    def can_send(self, n=1):
        """
        Checks if the specified number of orders can be sent within the current period.

        Args:
            n (int): Number of orders to check (default: 1).

        Returns:
            bool: True if the orders can be sent, False otherwise.
        """
        return self.remaining_orders() >= n
    


class TimerManager:
    # Manage all timers in one place
    def __init__(self):
        # Initialize timer timestamps with None
        self.timers = {
            'time_launch': None,
            'time_last_trade': None,
            'time_since_last_trade': None,
            'sample_next_ts': None,
            'update_slow_next_ts': None,
            'update_fast_next_ts': None,
            'email_next_ts': None,
            'daily_next_ts': None,
            'hourly_next_ts': None,
            'warnings_next_ts': None,
            'connection_drop_ts': None,
            'exp_px_move_ts': None,
            'mgnRatio_ts': None
        }

        # Default time periods for updates (in minutes)
        self.timer_defaults = {
            'sample_period': 10,
            'update_fast_period': 1 / 60,
            'update_slow_period': 1,
            'email_period': 6 * 60,
            'daily_period': 4 * 60,
            'hourly_period': 60,
            'warning_period': 30,
            'connection_period': 10,
            'px_move_period': 5,
            'mgnRatio_period': 20
        }

        # Set initial timestamps
        self.set_initial_timestamps()

        # Initialize ezTimers and requests timers
        self.init_timers()

    @asynccontextmanager
    async def timer(self, timer_name):
        """Asynchronous context manager for timers."""
        if timer_name in self.ez_timers:
            self.ez_timers[timer_name].start()
            log.debug(f"Timer '{timer_name}' started (async) ''''''''''''''''''''''''''''")
        try:
            yield
        finally:
            if timer_name in self.ez_timers:
                self.ez_timers[timer_name].stop()
                elapsed = self.ez_timers[timer_name].elapsed
                
                log.debug(f"Timer '{timer_name}' stopped (async).{elapsed} ^^^^^^^^^^^^^^^^^^")

    @contextmanager
    def sync_timer(self, timer_name):
        """Synchronous context manager for timers."""
        if timer_name in self.ez_timers:
            self.ez_timers[timer_name].start()
            log.debug(f"Timer '{timer_name}' started (sync) ''''''''''''''''''''''''''''")
        try:
            yield
        finally:
            if timer_name in self.ez_timers:
                self.ez_timers[timer_name].stop()
                elapsed = self.ez_timers[timer_name].elapsed
                log.debug(f"Timer '{timer_name}' stopped (sync). {elapsed} ^^^^^^^^^^^^^^^^^^")

    def set_initial_timestamps(self):
        now = datetime.now()
        self.timers['time_launch'] = time.time()  # Lets you know when Orion was first launched
        self.timers['time_since_last_trade'] = 0  # Track time of last trade on system
        self.timers['sample_next_ts'] = now + timedelta(minutes=self.timer_defaults['sample_period'])
        self.timers['update_fast_next_ts'] = now + timedelta(minutes=self.timer_defaults['update_fast_period'])
        self.timers['update_slow_next_ts'] = now + timedelta(minutes=self.timer_defaults['update_slow_period'])
        self.timers['email_next_ts'] = now + timedelta(minutes=self.timer_defaults['email_period'])
        self.timers['daily_next_ts'] = now + timedelta(minutes=self.timer_defaults['daily_period'])
        self.timers['hourly_next_ts'] = now + timedelta(minutes=self.timer_defaults['hourly_period'])
        self.timers['warnings_next_ts'] = now
        self.timers['connection_drop_ts'] = now  # Initial value for connection drop timestamp
        self.timers['exp_px_move_ts'] = now + timedelta(minutes=self.timer_defaults['px_move_period'])
        self.timers['mgnRatio_ts'] = now + timedelta(minutes=self.timer_defaults['mgnRatio_period'])

    def init_timers(self):
        self.ez_timers = {
            'main_timer': eztimer(name='Main timer'),
            'heartbeat_timer': eztimer(name='heartbeat_timer'),  # Requests timer
            'get_data_timer': eztimer(name='ws1: public data freq'),
            'get_pm_timer': eztimer(name='ws2: private data freq'),
            'process_public_timer': eztimer(name='process public', ignore_restarts=False),
            'process_private_timer': eztimer(name='process private', ignore_restarts=True),
            'vwap_timer': eztimer(name='vwap_timer'),  # Requests timer
            'stack_update_timer': eztimer(name='stack update', ignore_restarts=False),
            'queue_loop' : eztimer(name='queue_loop', ignore_restarts=False),
            'trade': eztimer(name='trade', ignore_restarts=False),
            'process_orders' : eztimer(name='process_orders', ignore_restarts=False),

            'process_trades': eztimer(name='process_trades', ignore_restarts=False),
            'process_OPTS': eztimer(name='process_OPTS', ignore_restarts=False),
            'process_vols': eztimer(name='process_vols', ignore_restarts=False),
            'process_okx_positions': eztimer(name='process_okx_positions', ignore_restarts=False),
            'process_okx_account': eztimer(name='process_okx_account', ignore_restarts=True),
            
            'process_implied_fwds': eztimer(name='process_implied_fwds', ignore_restarts=False),
            'update_ES_futures': eztimer(name='update_ES_futures', ignore_restarts=False),
            'update_fills': eztimer(name='update_fills', ignore_restarts=True),
            'update_risk_timer': eztimer(name='update_risk'),
            'update_tickets_timer': eztimer(name='update_tickets_timer'),  # Requests timer
            'update_AI_forecast': eztimer(name='update_AI_forecast'),  # AI calc times
            'update_AI_forecast2': eztimer(name='update_AI_forecast2'),  # AI calc times
            'update_fast': eztimer(name='update_fast'),
            'update_slow': eztimer(name='update_slow'),
            'overwatch_timer': eztimer(name='overwatch'),
            'instaTrade': eztimer(name='instaTrade'),
            'dDelta_timer': eztimer(name='dDelta_timer'),
            'system_status_timer': eztimer(name='system_status_timer'),  # Requests timer
            'check_if_update_req_timer': eztimer(name='check_if_update_req'),
            'calc_targets_timer': eztimer(name='calc_targets'),

            'issue_tickets_okx': eztimer(name='issue tickets_okx', ignore_restarts=False),
            'inbetween_overwatch': eztimer(name='overwatch'),
            'funding_stats_timer': eztimer(name='funding_stats_timer'),  # Measure CSV write times
            'vol_stats_timer': eztimer(name='vol_stats_timer'),  # Measure CSV write times
            'write_timer': eztimer(name='write_timer'),  # Measure CSV write times
        }
        
        self.req_timers = {
            'amend_timer': RequestsTimer(name='amend_timer'),  # Requests timer
            'issue_trades': RequestsTimer(name='issue_trades')
        }
        # timers for tracking data latency
        self.latency_timers = {'latencyT_OPTS':latency_timer(name='ws1: latency OPTS'),
                               'latencyT_swap' :latency_timer(name='ws1: latency swap'),
                               'latencyT_f1' : latency_timer(name='ws1: latency fwd1'),
                               'latencyT_f2' : latency_timer(name='ws1: latency fwd2'),
                               'latencyT_f3' : latency_timer(name='ws1: latency fwd3'),
                               'latencyT_f4' : latency_timer(name='ws1: latency fwd4'),
                               'latencyT_f5' : latency_timer(name='ws1: latency fwd5'),
                               'latencyT_f6' : latency_timer(name='ws1: latency fwd6'),
                               'latencyT_idx': latency_timer(name='ws1: latency index')}




#### east stat tools
class stat_tools:
    def __init__(self):
        self.name = 'stat_tools'
    def get_EMA(self, price_data, window, clean=True):
        result = price_data['c'].ewm(span=window, adjust=False).mean()

        if clean:
            return result.dropna()
        else:
            return result

    def get_SMA(self, price_data, window, clean=True):
        # Calculate exponentially smoothed moving average
        result = price_data['c'].rolling(window=window, center=False).mean()

        if clean:
            return result.dropna()
        else:
            return result

    def get_raw(self, price_data, window, trading_periods, clean=True):
        # get the raw vol
        log_return = (price_data['c'] / price_data['c'].shift(1)).apply(np.log)

        result = log_return.rolling(window=window, center=False).std() * math.sqrt(trading_periods)

        if clean:
            return result.dropna()
        else:
            return result


    def get_skew(self, price_data, window, clean=True):

        log_return = (price_data['c'] / price_data['c'].shift(1)).apply(np.log)

        result = log_return.rolling(
            window=window,
            center=False
        ).skew()

        if clean:
            return result.dropna()
        else:
            return result


    def get_kurtosis(self, price_data, window, clean=True):

        log_return = (price_data['c'] / price_data['c'].shift(1)).apply(np.log)

        result = log_return.rolling(
            window=window,
            center=False
        ).kurt()

        if clean:
            return result.dropna()
        else:
            return result


    def get_GKYZ(self, price_data, window, trading_periods, clean=True):
        # Calculated Garman-Klass-Yang Zhang vol (which takes into consideration high vs low, open/clooses, jumps
        log_ho = (price_data['h'] / price_data['o']).apply(np.log) # exteme high
        log_lo = (price_data['l'] / price_data['o']).apply(np.log) # extreme low
        log_co = (price_data['c'] / price_data['o']).apply(np.log)  # regular vol (i.e close open)

        log_oc = (price_data['o'] / price_data['c'].shift(1)).apply(np.log)  # overnight jumpps
        log_oc_sq = log_oc**2  # oc squared

        log_cc = (price_data['c'] / price_data['c'].shift(1)).apply(np.log)  # close over close, normal vol
        log_cc_sq = log_cc**2  # normal vol squared

        rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)

        close_vol = log_cc_sq.rolling(window=window, center=False).sum() * (1.0 / (window - 1.0))
        open_vol = log_oc_sq.rolling(window=window, center=False).sum() * (1.0 / (window - 1.0))
        window_rs = rs.rolling(window=window, center=False).sum() * (1.0 / (window - 1.0))

        k = 0.34 / (1.34 + (window + 1) / (window - 1))

        result = (open_vol + k * close_vol + (1 - k) * window_rs).apply(np.sqrt) * math.sqrt(trading_periods)

        if clean:
            return result.dropna()
        else:
            return result


## config setup

def create_config():
    import configparser
    config = configparser.ConfigParser()
    config['email'] = {'sender_address': 'sender@something.com',
                         'sender_pass': 'apasswordgoeshere',
                         'receiver_address': 'sender@something.com'}

    config['email_updates'] = {}
    config['email_updates']['user1'] = 'hg'

    config['directories'] = {'logs': './logs',
            'encoded_key1': 'EMPTY',
            'encoded_key2': 'EMPTY'
            }

    config['yield_parameters'] = {}
    config['yield_parameters']['set_denominator'] = 'index'  #this can be index or spot price
    config['yield_parameters']['day_count'] = '365'
    config['yield_parameters']['Rf'] = '0.05'  # risk free interest rate

    with open('.orion_rc', 'w') as configfile:
      config.write(configfile)

## lookups
def closest(lst, target):
    # get closest value in ordered list, where list is lst
    return lst[min(range(len(lst)), key = lambda i: abs(lst[i]-target))]


## managing stack and checksum
def get_signed_value(unsigned_value):
    bitsize = 32
    return unsigned_value if unsigned_value < (1 << bitsize-1) else unsigned_value - (1 << bitsize)

def create_checksum_string(bids, asks):
    bids = (f"{price}:{qty}" for price, qty, _, _ in bids)
    asks = (f"{price}:{qty}" for price, qty, _, _ in asks)
    merged = [item
              for pair in itertools.zip_longest(bids, asks)
              for item in pair
              if item is not None]
    return ":".join(merged)

def check_checksum(item):
    bids = item['bids'][:25]
    asks = item['asks'][:25]
    string = create_checksum_string(bids, asks)
    checksum = item['checksum']
    unsigned = zlib.crc32(string.encode('utf8'))
    signed = get_signed_value(unsigned)
    return signed == checksum

def update_side(old_levels, new_levels, reverse):
    level_map = {k[0]: k for k in old_levels}

    for update in new_levels:
        price, qty, _, _ = update
        if qty == 0:
            level_map.pop(price, None)
        else:
            level_map[price] = update
    return [level_map[k] for k in sorted(level_map.keys(), reverse=reverse)]


## Others

def checkfloat(x):
    try:
        x = f"{float(x):.5g}"

        return x
    except Exception:
        return x

def round_it(x, sig=5):
    try:
        if isinstance(x, str):
            if x == '':
                return 0
            else:
                x = float(x)
        if x != 0 and x is not None:
            x = round(x, sig-int(floor(log10(abs(x))))-1)
            return x
        elif x == 0 or x is None:
            return 0
    except Exception as e:
        log.error(f'round_it error: {e}\n x={x} and type is = {type(x)}')


def format_decimal(value: Decimal, decimal_places: int = 6) -> str:
    """
    Format a Decimal value for display, rounding to the specified number of decimal places.

    Args:
        value (Decimal): The Decimal value to format.
        decimal_places (int): The number of decimal places to round to.

    Returns:
        str: The formatted value as a string.
    """
    if value is None:
        return "N/A"
    return f"{value.quantize(Decimal('0.' + '0' * decimal_places)):,.{decimal_places}f}"

def check_strike_distance(orion_instance, threshold_bps=500):
    """
    Checks if any options in the portfolio are close to their strike prices.
    Now fetches options from risk_man.

    Args:
        orion_instance: An instance of the Orion class containing risk_man data, vwap_swap data, etc.
        threshold_bps (int): The threshold in basis points for closeness.

    Returns:
        list: List of option contracts close to their strike, otherwise empty list.
    """

    approaching_strikes = []
    options_dict = {}  # Default to empty dictionary
    if orion_instance.risk_man.ext_risk['all_exch'].get('BTC'): # Check if BTC data is available
      options_dict = orion_instance.risk_man.ext_risk['all_exch']['BTC'].risk.positions.get('options', {}) # Access directly
    if not options_dict:
        return approaching_strikes  # Handle case where there are no options

    spot_price = orion_instance.vwap_swap.get('mid')  # Ensure you're using the right mid-price source
    if spot_price is None:
          print('check_strike_distance> could not get spot price')
          return approaching_strikes  # Check spot price is there

    for instId, details in options_dict.items():
        if details.get('strike') is not None:
            K = float(details['strike']) # make sure K is numeric
            dist_bps = round((10000 * abs(spot_price - K) / spot_price), 1)

            if dist_bps <= threshold_bps:
                approaching_strikes.append({'instId': instId, 'dist': dist_bps, 'K': K, 'type': details['option_type']})
        else:
            print (f'check_strike_distance> K value missing from {instId}')

    return approaching_strikes


def download_yfinance_data(tickers, end_date):
    print(f"Downloading data for {', '.join(tickers)}...")
    data = yf.download(tickers, end=end_date, interval='1m')

    # Keep only 'Close' prices
    if isinstance(data.columns, pd.MultiIndex):
        # Multiple tickers case
        data = data['Close']
    else:
        # Single ticker case
        data = data[['Close']]
        data.columns = pd.MultiIndex.from_product([['Close'], tickers])

    return data

