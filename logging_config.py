import logging
from logging.handlers import RotatingFileHandler
import os
from datetime import datetime
import configparser
import utils    

# Define a custom log level for detailed debug
VERBOSE = 15  # Custom log level between DEBUG (10) and INFO (20)
logging.addLevelName(VERBOSE, "VERBOSE")

def verbose(self, message, *args, **kwargs):
    if self.isEnabledFor(VERBOSE):
        # Use stacklevel=2 to point to the caller of the verbose method
        self._log(VERBOSE, message, args, **kwargs, stacklevel=2)

logging.Logger.verbose = verbose

# Set up log file paths

# logging setup
# get config details
config = configparser.RawConfigParser()
if os.path.isfile('.orion_rc'):
    config.read('.orion_rc')
else:
    utils.create_config()
    config.read('.orion_rc')

# set up logging (order of imports somehow affects how this works)
dir_name = config['directories']['logs']

filename = datetime.now().strftime("%H%M_%d%m")
filename = filename + '_orion'
suffix = '.log'
logfile = os.path.join(dir_name, filename + suffix)


# Set the maximum log file size (e.g., 5 MB) and the number of backup files to keep
max_log_size = 3 * 1024 * 1024  # 5 MB
backup_count = 3  # Number of backup files to keep

# General logger setup
logging.basicConfig(
    handlers=[RotatingFileHandler(logfile, maxBytes=max_log_size, backupCount=backup_count)],
    format='%(asctime)s:%(msecs)d:%(levelname)-8s [%(filename)s:%(lineno)d] %(message)s',
    datefmt='%H:%M:%S',
    level=logging.DEBUG  # Set the root logger level to DEBUG or VERBOSE
    #level=logging.INFO  # Set the root logger level to DEBUG or VERBOSE
)

# Create a logger instance
log = logging.getLogger(__name__)


# Set log levels for specific libraries
logging.getLogger("asyncio").setLevel(logging.DEBUG)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)
logging.getLogger("yfinance").setLevel(logging.WARNING)
logging.getLogger("peewee").setLevel(logging.WARNING)
logging.getLogger("numba").setLevel(logging.WARNING)
logging.getLogger("websockets").setLevel(logging.INFO)  # Change to DEBUG for more details



class LoggerAdapter(logging.LoggerAdapter):
    log.warning ("LoggerAdapter being used")
    """Add connection ID and client IP address to websockets logs."""
    def process(self, msg, kwargs):
        try:
            websocket = kwargs["extra"]["websocket"]
        except KeyError:
            return msg, kwargs
        xff = websocket.request_headers.get("X-Forwarded-For")
        return f"{websocket.id} {xff} {msg}", kwargs
