/* uefi.h — the minimal UEFI subset DirectLLM needs (UEFI 2.x spec). Built with clang -target x86_64-unknown-windows,
 * so the default calling convention already is the UEFI (MS x64) one. */
#ifndef UEFI_H
#define UEFI_H
#include <stdint.h>

typedef uint64_t EFI_STATUS;
typedef void *EFI_HANDLE, *EFI_EVENT;
typedef uint16_t CHAR16;
typedef uint64_t UINTN;
typedef uint8_t BOOLEAN;
#define EFI_SUCCESS 0
#define EFI_ERR(x) (0x8000000000000000ull | (x))
#define EFI_UNSUPPORTED EFI_ERR(3)
#define EFI_NOT_READY EFI_ERR(6)
#define EFI_BUFFER_TOO_SMALL EFI_ERR(5)
#define EFI_NOT_FOUND EFI_ERR(14)

typedef struct { uint32_t a; uint16_t b, c; uint8_t d[8]; } EFI_GUID;

typedef struct { uint64_t sig; uint32_t rev, size, crc, rsv; } EFI_TABLE_HEADER;

typedef struct { uint16_t scan; CHAR16 ch; } EFI_INPUT_KEY;
typedef struct EFI_STIN {
    EFI_STATUS (*Reset)(struct EFI_STIN *, BOOLEAN);
    EFI_STATUS (*ReadKeyStroke)(struct EFI_STIN *, EFI_INPUT_KEY *);
    EFI_EVENT WaitForKey;
} EFI_SIMPLE_TEXT_INPUT_PROTOCOL;

typedef struct EFI_STOUT {
    EFI_STATUS (*Reset)(struct EFI_STOUT *, BOOLEAN);
    EFI_STATUS (*OutputString)(struct EFI_STOUT *, const CHAR16 *);
    void *TestString, *QueryMode, *SetMode, *SetAttribute;
    EFI_STATUS (*ClearScreen)(struct EFI_STOUT *);
    void *SetCursorPosition, *EnableCursor, *Mode;
} EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL;

enum { EfiReservedMemoryType, EfiLoaderCode, EfiLoaderData, EfiBootServicesCode, EfiBootServicesData,
       EfiRuntimeServicesCode, EfiRuntimeServicesData, EfiConventionalMemory };
enum { AllocateAnyPages, AllocateMaxAddress, AllocateAddress };
typedef struct { uint32_t Type, pad; uint64_t PhysicalStart, VirtualStart, NumberOfPages, Attribute; } EFI_MEMORY_DESCRIPTOR;

#define EVT_TIMER 0x80000000u
#define EVT_NOTIFY_SIGNAL 0x00000200u
#define TPL_CALLBACK 8
#define EFI_OPEN_PROTOCOL_GET_PROTOCOL 2

typedef struct {
    EFI_TABLE_HEADER Hdr;
    void *RaiseTPL, *RestoreTPL;
    EFI_STATUS (*AllocatePages)(int type, int memtype, UINTN pages, uint64_t *addr);
    EFI_STATUS (*FreePages)(uint64_t addr, UINTN pages);
    EFI_STATUS (*GetMemoryMap)(UINTN *size, EFI_MEMORY_DESCRIPTOR *map, UINTN *key, UINTN *dsize, uint32_t *dver);
    EFI_STATUS (*AllocatePool)(int memtype, UINTN size, void **buf);
    EFI_STATUS (*FreePool)(void *buf);
    EFI_STATUS (*CreateEvent)(uint32_t type, UINTN tpl, void (*fn)(EFI_EVENT, void *), void *ctx, EFI_EVENT *ev);
    void *SetTimer, *WaitForEvent, *SignalEvent, *CloseEvent, *CheckEvent;
    void *InstallProtocolInterface, *ReinstallProtocolInterface, *UninstallProtocolInterface;
    EFI_STATUS (*HandleProtocol)(EFI_HANDLE, const EFI_GUID *, void **);
    void *Reserved, *RegisterProtocolNotify, *LocateHandle, *LocateDevicePath, *InstallConfigurationTable;
    void *LoadImage, *StartImage, *Exit, *UnloadImage, *ExitBootServices;
    void *GetNextMonotonicCount;
    EFI_STATUS (*Stall)(UINTN us);
    EFI_STATUS (*SetWatchdogTimer)(UINTN timeout, uint64_t code, UINTN size, const CHAR16 *data);
    void *ConnectController, *DisconnectController, *OpenProtocol, *CloseProtocol, *OpenProtocolInformation;
    void *ProtocolsPerHandle, *LocateHandleBuffer;
    EFI_STATUS (*LocateProtocol)(const EFI_GUID *, void *reg, void **);
} EFI_BOOT_SERVICES;

enum { EfiResetCold, EfiResetWarm, EfiResetShutdown };
typedef struct {
    EFI_TABLE_HEADER Hdr;
    void *GetTime, *SetTime, *GetWakeupTime, *SetWakeupTime, *SetVirtualAddressMap, *ConvertPointer;
    void *GetVariable, *GetNextVariableName, *SetVariable, *GetNextHighMonotonicCount;
    void (*ResetSystem)(int type, EFI_STATUS st, UINTN size, void *data);
} EFI_RUNTIME_SERVICES;

typedef struct {
    EFI_TABLE_HEADER Hdr;
    CHAR16 *FirmwareVendor;
    uint32_t FirmwareRevision;
    EFI_HANDLE ConsoleInHandle;
    EFI_SIMPLE_TEXT_INPUT_PROTOCOL *ConIn;
    EFI_HANDLE ConsoleOutHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *ConOut;
    EFI_HANDLE StandardErrorHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *StdErr;
    EFI_RUNTIME_SERVICES *RuntimeServices;
    EFI_BOOT_SERVICES *BootServices;
    UINTN NumberOfTableEntries;
    void *ConfigurationTable;
} EFI_SYSTEM_TABLE;

typedef struct {
    uint32_t Revision;
    EFI_HANDLE ParentHandle;
    EFI_SYSTEM_TABLE *SystemTable;
    EFI_HANDLE DeviceHandle;
    void *FilePath, *Reserved;
    uint32_t LoadOptionsSize;
    void *LoadOptions;
    void *ImageBase;
    uint64_t ImageSize;
} EFI_LOADED_IMAGE_PROTOCOL;

#define EFI_FILE_MODE_READ 1ull
typedef struct EFI_FILE {
    uint64_t Revision;
    EFI_STATUS (*Open)(struct EFI_FILE *, struct EFI_FILE **, const CHAR16 *name, uint64_t mode, uint64_t attr);
    EFI_STATUS (*Close)(struct EFI_FILE *);
    EFI_STATUS (*Delete)(struct EFI_FILE *);   /* also closes the handle */
    EFI_STATUS (*Read)(struct EFI_FILE *, UINTN *size, void *buf);
    EFI_STATUS (*Write)(struct EFI_FILE *, UINTN *size, const void *buf);
    void *GetPosition, *SetPosition;
    EFI_STATUS (*GetInfo)(struct EFI_FILE *, const EFI_GUID *, UINTN *size, void *buf);
    void *SetInfo;
    EFI_STATUS (*Flush)(struct EFI_FILE *);
} EFI_FILE_PROTOCOL;
#define EFI_FILE_MODE_WRITE  2ull
#define EFI_FILE_MODE_CREATE 0x8000000000000000ull
typedef struct { uint64_t Size, FileSize, PhysicalSize; uint8_t times[48]; uint64_t Attribute; CHAR16 FileName[1]; } EFI_FILE_INFO;

typedef struct EFI_SFS {
    uint64_t Revision;
    EFI_STATUS (*OpenVolume)(struct EFI_SFS *, EFI_FILE_PROTOCOL **root);
} EFI_SIMPLE_FILE_SYSTEM_PROTOCOL;

typedef struct { uint32_t Package, Core, Thread; } EFI_CPU_PHYSICAL_LOCATION;
typedef struct { uint64_t ProcessorId; uint32_t StatusFlag; EFI_CPU_PHYSICAL_LOCATION Location;
                 uint8_t ext[24]; } EFI_PROCESSOR_INFORMATION;   /* ext: UEFI 2.7 extended location, unused */
#define PROCESSOR_AS_BSP_BIT 1u
#define PROCESSOR_ENABLED_BIT 2u
typedef struct EFI_MP {
    EFI_STATUS (*GetNumberOfProcessors)(struct EFI_MP *, UINTN *n, UINTN *enabled);
    EFI_STATUS (*GetProcessorInfo)(struct EFI_MP *, UINTN cpu, EFI_PROCESSOR_INFORMATION *);
    EFI_STATUS (*StartupAllAPs)(struct EFI_MP *, void (*fn)(void *), BOOLEAN single, EFI_EVENT ev, UINTN us,
                                void *arg, UINTN **failed);
    EFI_STATUS (*StartupThisAP)(struct EFI_MP *, void (*fn)(void *), UINTN cpu, EFI_EVENT ev, UINTN us,
                                void *arg, BOOLEAN *finished);
    void *SwitchBSP, *EnableDisableAP;
    EFI_STATUS (*WhoAmI)(struct EFI_MP *, UINTN *cpu);
} EFI_MP_SERVICES_PROTOCOL;

static const EFI_GUID LOADED_IMAGE_GUID = {0x5B1B31A1, 0x9562, 0x11d2, {0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B}};
static const EFI_GUID SFS_GUID = {0x964e5b22, 0x6459, 0x11d2, {0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b}};
static const EFI_GUID FILE_INFO_GUID = {0x09576e92, 0x6d3f, 0x11d2, {0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b}};
static const EFI_GUID MP_GUID = {0x3fdda605, 0xa76e, 0x4f46, {0xad, 0x29, 0x12, 0xf4, 0x53, 0x1b, 0x3d, 0x08}};
#endif
