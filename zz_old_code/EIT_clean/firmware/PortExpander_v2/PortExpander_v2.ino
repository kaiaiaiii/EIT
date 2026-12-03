/* drives 8 MCP23017 for a total of 128 outputs
 * for some reason, the MCP dont accept address 0x27 (A0-A2 all high)
 * and instead repond with a spourious NACK after being addressed
 * which is interpreted as bus error 4 (unknown error)
 * So instead I set up two I2C busses in software, which share the same data
 * line but posess different clock lines. Bus 0 (I2C0) addresses MCP0-MCP6 using
 * the addresses 0x20-0x26, I2C1 adresses MCP7 under address 0x20
 */

#include <SoftWire.h>
#include <AsyncDelay.h>

const uint8_t MCP_IODIRA = 0x00;
const uint8_t MCP_IODIRB = 0x01;
const uint8_t MCP_GPIOA  = 0x12;
const uint8_t MCP_GPIOB  = 0x13;
const uint8_t MCP_OLATA  = 0x14;
const uint8_t MCP_OLATB  = 0x15;

// I2C Port 0: SDA: A4, SCL: A5
// I2C Port 1: SDA: A4, SCL: A3
// usage: SoftWire I2C(SDA, SCL)
SoftWire I2C0(A4, A5);
SoftWire I2C1(A4, A3);
char I2C0TxBuffer[8];
char I2C0RxBuffer[8];
char I2C1TxBuffer[8];
char I2C1RxBuffer[8];

// Reset Pins:
const int MCP_Reset = A2;

// Bit buffer for the individual channels
unsigned long CH_Bits[4];

// Output buffer for the MCP:
unsigned int MCP_buffer[8];

// which inputs are selected? (0..31, -1 for None)
int CH0 = -1;
int CH1 = -1;
int CH2 = -1;
int CH3 = -1;


// Zuordnung der Bits im Puffer zu den Ports A, B
const int row0[] = {8,0,9,1,10,2,11,3};
const int row1[] = {7,15,6,14,5,13,4,12};

// Buffer for the serial port
String inputString = "";         // string to hold incoming data
boolean stringComplete = false;  // whether the string is complete


void setup(void)
{
  // setup IO pins:
  // onboard LED
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  // reset line to the MCP chips
  pinMode(MCP_Reset, OUTPUT);
  digitalWrite(MCP_Reset, LOW);
  delay(10);
  digitalWrite(MCP_Reset, HIGH);
  delay(10);
  
  // Configure both I2C interfaces
  I2C0.setTxBuffer(I2C0TxBuffer, sizeof(I2C0TxBuffer));
  I2C0.setRxBuffer(I2C0RxBuffer, sizeof(I2C0RxBuffer));
  I2C0.setTimeout_ms(10);
  I2C0.begin();
  
  I2C1.setTxBuffer(I2C1TxBuffer, sizeof(I2C1TxBuffer));
  I2C1.setRxBuffer(I2C1RxBuffer, sizeof(I2C1RxBuffer));
  I2C1.setTimeout_ms(10);
  I2C1.begin();

  // initialize port expanders (output, all pins high)
  configure_MCP();
  updateMCP();
  
  // Start serial interface
  inputString.reserve(20);
  Serial.begin(115200);
  Serial.println("EIT multiplexer online");

}

void loop(void)
{ 
  if (stringComplete) {
    command_handler(inputString);
    inputString = "";
    stringComplete = false;
  }
}


void clear_buffer(void) {
  for (int ch=0; ch<4; ch++) {
    CH_Bits[ch] = 0L;
  }
}

void select_input(int ch, int input) {
  CH_Bits[ch] |= 1L<<input;
}


void updateMCP () {
  //clear buffer
  for (int buf=0; buf<8; buf++) {
    MCP_buffer[buf] = 0;
  }

  unsigned int offset=0;
  char bits_ = 0;
  
  // Neusortierung der Bits auf die 8 IO expander
  // Viel Glück das zu verstehen :-)
  for (int ch=0; ch<4; ch++) {
    for (int byte_=0; byte_<4; byte_++) {
      offset = 1;
      if (ch>1) {
        offset = 0;
      }
      bits_ = (CH_Bits[ch]>>(byte_*8))&0xFF;
      for (int j=0; j<8; j++) {             // Bits in byte_ nummerieren
        if ((bits_>>j)&0x1) {
          if (!(ch&0x1)) {                   // gerade Kanalnummer
            MCP_buffer[2*byte_+offset] |= 1<<row0[j];
          }
          else {                            // gerade Kanalnummer
            MCP_buffer[2*byte_+offset] |= 1<<row1[j];
          }
        }
      }
    }
  }

  // Die Daten auf die IO Expander schreiben (negiert, da inverse Logik)
  for (uint8_t i = 0; i<8; i++) {
    uint8_t address = 0x20+i;
    
    uint8_t data;
    data = MCP_buffer[i]&0xFF;                      // Daten für Port A
    I2C_write_register(address, MCP_GPIOA, ~data);  //
    data = (MCP_buffer[i]>>8)&0xFF;                 // Daten für Port B
    I2C_write_register(address, MCP_GPIOB, ~data);  //
  }
}


void configure_MCP(void) {
  for (uint8_t i = 0; i<8; i++) {
    I2C_write_register(i+0x20, MCP_GPIOA, 0xFF);  //Set all pins high
    I2C_write_register(i+0x20, MCP_GPIOB, 0XFF);  //Set all pins high
    I2C_write_register(i+0x20, MCP_IODIRA, 0x00); //Set all pins as output
    I2C_write_register(i+0x20, MCP_IODIRB, 0x00); //Set all pins as output
    I2C_write_register(i+0x20, MCP_GPIOA, 0xFF);  //Set all pins high
    I2C_write_register(i+0x20, MCP_GPIOB, 0XFF);  //Set all pins high
  }
}
  

// I2C helper function ------------------------------------------------
// lets me write to individual registers, maps writes to adresses > 0x27
// to the second I2C bus
void I2C_write_register(uint8_t I2C_ADR, uint8_t REG, uint8_t VAL){
  if (I2C_ADR<0x27) {
  I2C0.beginTransmission(I2C_ADR);
  I2C0.write(REG);
  I2C0.write(VAL);
  I2C0.endTransmission();
  }
  else  {
  I2C1.beginTransmission(I2C_ADR-0x07);
  I2C1.write(REG);
  I2C1.write(VAL);
  I2C1.endTransmission();
  }
}


// -------------- Command Interpretation ------------------
// once a complete string is received, it is handled here
void command_handler(String command) {
  
 //move motors to given absolute positions
  if (command.startsWith("ping")) {
    Serial.println("EIT multiplexer");
  }
  else if (command.startsWith("clear")) {  
    clear_buffer();
    updateMCP();
    Serial.println("OK");
  }
  else if (command.startsWith("set")) {  // Kommando: "set xx yy"
    int ch = command.substring(4).toInt();
    int input = command.substring(7).toInt();
    select_input(ch, input);
    //updateMCP();
    Serial.println("OK");

  }
  else if (command.startsWith("update")) {
    updateMCP();
    Serial.println("OK");
  }
  else {
    Serial.println("Syntax ERROR");
  }
}


  
//void printBinary32(unsigned long in32)
//{
//  for (int b = 31; b >= 0; b--)
//  {
//    Serial.print(bitRead(in32, b));
//  }
//}
//
//void printBinary8(uint8_t in8)
//{
//  for (int b = 7; b >= 0; b--)
//  {
//    Serial.print(bitRead(in8, b));
//  }
//}

// ----- Handles incoming characters on the serial port----
void serialEvent() {
  while (Serial.available()) {
    char inChar = (char)Serial.read();
    inputString += inChar;
    if (inChar == '\r') {
      stringComplete = true;
    }
  }
}
