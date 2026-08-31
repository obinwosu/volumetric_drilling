//==============================================================================
/*
    Software License Agreement (BSD License)
    Copyright (c) 2019-2022, AMBF
    (https://github.com/WPI-AIM/ambf)

    All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions
    are met:

    * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
    copyright notice, this list of conditions and the following
    disclaimer in the documentation and/or other materials provided
    with the distribution.

    * Neither the name of authors nor the names of its contributors may
    be used to endorse or promote products derived from this software
    without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
    LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
    FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
    COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
    INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
    BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
    LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
    LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
    ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
    POSSIBILITY OF SUCH DAMAGE.

    \author    <amunawar@jhu.edu>
    \author    Adnan Munawar
*/
//==============================================================================
#include "footpedal.h"

bool FootPedal::isDrillOn()
{
    if (m_isKeyboard) {
        return getButtonState(static_cast<int>(FootPedalKeyboardMap::BURR_STATE));
    }

    // Right button: start/stop latch. Big analog pedal: hold-to-drill (rest ~ -1, pressed toward +1).
    const bool startStopDown = getButtonState(static_cast<int>(FootPedalJoystickMap::START_STOP));
    if (startStopDown && !m_drillBtnPrevState){
        m_drillLatched = !m_drillLatched;
    }
    m_drillBtnPrevState = startStopDown;

    const bool analogPressed = getPedalState(0) > -0.5;
    return m_drillLatched || analogPressed;
}

bool FootPedal::isChangeBurrSizePressed(){
    bool val = false;
    bool burrChangeBtnCurrState;

    if (m_isKeyboard) {
        burrChangeBtnCurrState = getButtonState(static_cast<int>(FootPedalKeyboardMap::CHANGE_BURR_SIZE));
    } else {
        // Left = drill type, middle = drill size; this sim only cycles 1/2/4/6 mm burrs.
        burrChangeBtnCurrState =
            getButtonState(static_cast<int>(FootPedalJoystickMap::DRILL_TYPE)) ||
            getButtonState(static_cast<int>(FootPedalJoystickMap::CHANGE_BURR_SIZE));
    }

    if (m_burrChangeBtnPrevState == false && burrChangeBtnCurrState == true){
        val = true;
    }
    m_burrChangeBtnPrevState = burrChangeBtnCurrState;
    return val;
}

bool FootPedal::isCamClutchPressed(){
    if (m_isKeyboard) {
        return getButtonState(static_cast<int>(FootPedalKeyboardMap::CAM_CLUTCH));
    }
    // Floor unit buttons are drill type / size / start-stop, not camera clutch.
    return false;
}

bool FootPedal::isDeviceClutchPressed(){
    return false;
}